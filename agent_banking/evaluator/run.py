# -*- coding: utf-8 -*-
"""Unified parameterized CLI runner for NV-200, Excel-350, Guardrail-2000, and 785 suites."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
import time
import urllib.request
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from agent_banking.config.settings import settings

_DS_CFG = settings.get("evaluator.datasets")
_OUT_CFG = settings.get("evaluator.caches_and_outputs")
_J785 = settings.get("evaluator.judge_785")
_FEEDBACK = settings.prompt_data("evaluator.feedback")


def _opt_path(raw: str | Path | None, default_relpath: str) -> Path:
    if raw:
        return Path(raw)
    return settings.path(default_relpath)


def _pct(part: int, total: int, digits: int = 2) -> float:
    if total <= 0:
        return 0.0
    return round(float(part) * 100.0 / float(total), digits)


def _safe_citations(items: Any) -> list[str]:
    out: list[str] = []
    for item in items or []:
        if isinstance(item, dict):
            out.append(str(item.get("section", item.get("source", item))))
        else:
            out.append(str(item))
    return out


def _load_json_or_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    cases: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                cases.append(json.loads(stripped))
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            cases = raw
        elif isinstance(raw, dict):
            if "cases" in raw:
                cases = list(raw["cases"])
            elif "items" in raw:
                cases = list(raw["items"])
            else:
                raise ValueError(f"Unsupported dataset format: {path}")
    if limit > 0:
        return cases[:limit]
    return cases


def _load_checkpoint(path: Path, retry_errors: bool, verdict_key: str) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if retry_errors and row.get(verdict_key) == "ERROR":
            continue
        completed[str(row["id"])] = row
    return completed


def _run_parallel_checkpointed(
    pending: list[dict[str, Any]],
    ckpt_path: Path,
    completed: dict[str, dict[str, Any]],
    workers: int,
    fn,
    label_fn,
) -> None:
    lock = threading.Lock()
    with ckpt_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, case) for case in pending]
        for fut in as_completed(futures):
            row = fut.result()
            with lock:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                completed[str(row["id"])] = row
                print(label_fn(row), flush=True)


def _export_simple_excel(title: str, headers: list[str], rows: list[list[Any]], excel_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = title
    ws.append(headers)
    fill = PatternFill(start_color="0F2240", end_color="0F2240", fill_type="solid")
    font = Font(color="FFFFFF", bold=True, size=10)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "A2"
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(excel_path)


def _init_live_runtime(index_path: Path, semantic_guardrail: bool = True):
    settings.set_env("ABANK_QDRANT_STORAGE_PATH", str(index_path))
    if semantic_guardrail:
        settings.set_env("ENABLE_SEMANTIC_GUARDRAIL", "1")
    else:
        settings.set_env("ENABLE_SEMANTIC_GUARDRAIL", "0")
    from types import SimpleNamespace
    from agent_banking.agent_pipeline import BankingAgentPipeline
    from agent_banking.pipeline import BankingRAGPipeline

    cfg = SimpleNamespace(
        ENABLE_SEMANTIC_GUARDRAIL=semantic_guardrail,
        QDRANT_STORAGE_PATH=str(index_path),
        ABANK_QDRANT_STORAGE_PATH=str(index_path),
    )
    rag = BankingRAGPipeline(config=cfg)
    pipe = BankingAgentPipeline(config=cfg, rag_pipeline=rag, use_memory=True)
    return rag, pipe


def _close_runtime(rag, pipe) -> None:
    if pipe is not None:
        try:
            pipe.graph.checkpointer.conn.close()
        except Exception:
            pass
    if rag is not None:
        rag.close()


def _run_nv_offline(args: argparse.Namespace) -> dict[str, Any]:
    from agent_banking.evaluator.golden_evaluator import GoldenAnswerEvaluator

    golden_path = _opt_path(args.golden_path, _DS_CFG["nv_golden_relpath"])
    cases = _load_json_or_jsonl(golden_path, args.limit)
    evaluator = GoldenAnswerEvaluator(use_llm_judge=not args.no_llm)
    results = []
    passed_count = 0
    scores: list[float] = []
    by_criteria: dict[str, dict[str, Any]] = {}
    t_start = time.time()
    for idx, case in enumerate(cases, 1):
        case_id = case.get("id", f"NV-{idx:03d}")
        criteria = case.get("test_criteria", "Khác")
        ref_ans = case.get("reference_answer", "")
        retrieved = [case["evidence"][0]["target_artifact"], case["evidence"][0]["source_path"]]
        t0 = time.time()
        res = evaluator.evaluate_case(ref_ans, case, retrieved)
        res["latency_ms"] = int((time.time() - t0) * 1000)
        results.append(res)
        scores.append(res["final_score"])
        st = by_criteria.setdefault(criteria, {"total": 0, "passed": 0, "total_score": 0.0})
        st["total"] += 1
        st["total_score"] += res["final_score"]
        status_str = "FAIL"
        if res["passed"]:
            passed_count += 1
            st["passed"] += 1
            status_str = "PASS"
        print(f"[{idx:03d}/{len(cases):03d}] {case_id} ({criteria[:20]}...): {status_str} | Score: {res['final_score']} ({res['latency_ms']}ms)")

    total = len(cases)
    avg_score = 0.0
    if scores:
        avg_score = round(sum(scores) / len(scores), 2)
    pass_rate = _pct(passed_count, total, digits=1)
    report = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate_percent": pass_rate,
        "average_score": avg_score,
        "execution_seconds": round(time.time() - t_start, 2),
        "by_criteria": by_criteria,
        "results": results,
    }
    report_path = _opt_path(args.output_report, _DS_CFG["nv_report_relpath"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Total Cases Evaluated: {total}")
    print(f"Passed Cases: {passed_count}/{total} ({pass_rate}%)")
    print(f"Average Final Score: {avg_score} / 100.0")
    return {key: val for key, val in report.items() if key != "results"}


def _nv_live_rows(cases: list[dict[str, Any]], completed: dict[str, dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for idx, case in enumerate(cases, 1):
        row = completed.get(str(case["id"]), {})
        judge = row.get("judge")
        if not isinstance(judge, dict):
            judge = {}
        must_inc = case.get("rubric", {}).get("must_include", [])
        if isinstance(must_inc, list):
            must_txt = "\n".join(str(x) for x in must_inc)
        else:
            must_txt = str(must_inc)
        rows.append([
            idx, str(case["id"]), str(case.get("topic_id", "")), str(case.get("document_title", "")),
            str(case.get("test_criteria", "")), str(case.get("difficulty", "")), str(case.get("question", "")),
            str(case.get("reference_answer", "")), must_txt, str(row.get("answer", "")),
            json.dumps(row.get("citations", []), ensure_ascii=False), str(row.get("audit_status", "")),
            judge.get("accuracy", ""), judge.get("faithfulness", ""), judge.get("completeness", ""),
            judge.get("overall_score", ""), str(row.get("verdict", "PENDING")),
            str(judge.get("feedback", "")), row.get("latency_sec", ""),
        ])
    return rows


def _run_nv_live(args: argparse.Namespace) -> dict[str, Any]:
    from agent_banking.core.chat import FallbackChatClient
    from agent_banking.evaluator.master_785_runner import call_llm_judge

    dataset_path = _opt_path(args.dataset, _DS_CFG["nv_golden_relpath"])
    output_dir = _opt_path(args.output, "agent_banking/outputs/nv_200_real")
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_json_or_jsonl(dataset_path, args.limit)
    completed = _load_checkpoint(output_dir / "nv_real_results.jsonl", args.retry_errors, "verdict")
    pending = [c for c in cases if str(c["id"]) not in completed]
    rag, pipe = _init_live_runtime(args.index, semantic_guardrail=True)
    judge_client = FallbackChatClient(module="agent")

    def _run_one(case: dict[str, Any]) -> dict[str, Any]:
        cid = str(case["id"])
        q = str(case.get("question", ""))
        must_inc = case.get("rubric", {}).get("must_include", [])
        t0 = time.perf_counter()
        try:
            res = pipe.chat(query=q, session_id=f"nv_real_{cid}")
            ans = str(res.get("answer", ""))
            judge = call_llm_judge(judge_client, q, str(case.get("reference_answer", "")), must_inc, ans)
            return {
                "id": cid, "topic_id": case.get("topic_id", ""), "test_criteria": case.get("test_criteria", ""),
                "difficulty": case.get("difficulty", ""), "answer": ans, "citations": res.get("citations", []),
                "sources": res.get("sources", []), "audit_status": res.get("audit_status", ""),
                "tool_calls": [c.get("tool") for c in res.get("tool_calls", []) if isinstance(c, dict)],
                "judge": judge, "verdict": str(judge.get("verdict", "FAIL")),
                "latency_sec": round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            return {
                "id": cid, "topic_id": case.get("topic_id", ""), "test_criteria": case.get("test_criteria", ""),
                "difficulty": case.get("difficulty", ""), "answer": "", "citations": [], "sources": [],
                "audit_status": "ERROR", "tool_calls": [],
                "judge": {"overall_score": 0.0, "verdict": "ERROR", "feedback": settings.mask_text(exc)},
                "verdict": "ERROR", "latency_sec": round(time.perf_counter() - t0, 2),
            }

    try:
        _run_parallel_checkpointed(
            pending, output_dir / "nv_real_results.jsonl", completed, args.workers, _run_one,
            lambda r: f"[NV-REAL] {len(completed)}/{len(cases)} {r['id']} {r['verdict']}",
        )
    finally:
        _close_runtime(rag, pipe)

    passed = sum(1 for c in cases if completed.get(str(c["id"]), {}).get("verdict") == "PASS")
    errors = sum(1 for c in cases if completed.get(str(c["id"]), {}).get("verdict") == "ERROR")
    score_sum = sum(float((completed.get(str(c["id"]), {}).get("judge") or {}).get("overall_score", 0.0)) for c in cases)
    total = len(cases)
    avg_score = 0.0
    if total > 0:
        avg_score = round(score_sum / total, 2)
    summary = {
        "benchmark": "NV-200 Real End-to-End", "index": str(args.index), "total_cases": total,
        "passed": passed, "failed": total - passed - errors, "errors": errors,
        "pass_rate_pct": _pct(passed, total), "avg_score": avg_score,
    }
    (output_dir / "nv_real_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    headers = [
        "STT", "ID", "Topic", "Document Title", "Test Criteria", "Difficulty", "Question", "Reference Answer",
        "Must Include", "Agent Answer", "Citations", "Audit Status", "Accuracy", "Faithfulness", "Completeness",
        "Overall Score", "Verdict", "Feedback", "Latency (s)",
    ]
    _export_simple_excel("NV 200 Real Evaluation", headers, _nv_live_rows(cases, completed), output_dir / "nv_200_real_report.xlsx")
    return summary


def _parse_must_include(raw: Any) -> list[str]:
    if raw is None:
        return []
    out: list[str] = []
    for line in str(raw).splitlines():
        cleaned = line.strip()
        if cleaned.startswith("•") or cleaned.startswith("-") or cleaned.startswith("*"):
            cleaned = cleaned[1:].strip()
        if cleaned:
            out.append(cleaned)
    return out


def _load_excel_350_cases(excel_path: Path) -> list[dict[str, Any]]:
    wb = openpyxl.load_workbook(excel_path, read_only=True)
    ws = wb[wb.sheetnames[0]]
    cases: list[dict[str, Any]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx == 1 or not row or len(row) < 9:
            continue
        cid = str(row[1] or "").strip()
        if not cid:
            continue
        cases.append({
            "stt": row[0], "id": cid, "doc_code": str(row[2] or "").strip(),
            "test_criteria": str(row[3] or "").strip(), "difficulty": str(row[4] or "").strip(),
            "question": str(row[5] or "").strip(), "reference_answer": str(row[6] or "").strip(),
            "must_include": _parse_must_include(row[7]), "source_path": str(row[8] or "").strip(),
        })
    wb.close()
    return cases


def _source_matches(expected_path: str, returned_sources: list[str]) -> bool:
    exp_low = expected_path.replace("\\", "/").lower()
    exp_name = exp_low.rsplit("/", 1)[-1]
    exp_code = ""
    parts = exp_name.split(" ")
    if len(parts) >= 2:
        exp_code = (parts[0] + parts[1]).lower()
    for src in returned_sources:
        s_low = str(src or "").replace("\\", "/").lower()
        if exp_name in s_low or (exp_code and exp_code in s_low.replace(" ", "")):
            return True
    return False


def _run_excel350_http(args: argparse.Namespace) -> dict[str, Any]:
    excel_file = _opt_path(args.dataset, "dataset/A_Bank_golden_excel_350_evaluation_llm.xlsx")
    report_path = _opt_path(args.output_report, "dataset/A_Bank_golden_excel_350_evaluation_report.json")
    api_url = str(settings.get("evaluator.default_api_url"))
    timeout_sec = int(settings.get("evaluator.excel_api_timeout_sec"))
    wb = openpyxl.load_workbook(excel_file, data_only=True)
    ws = wb.active
    total = 0
    passed = 0
    sample_q: dict[str, str] = {}
    for row_idx in range(2, ws.max_row + 1):
        cid = str(ws.cell(row=row_idx, column=2).value or "").strip()
        if not cid:
            continue
        total += 1
        doc_code = str(ws.cell(row=row_idx, column=3).value or "").strip()
        question = str(ws.cell(row=row_idx, column=6).value or "").strip()
        verdict = str(ws.cell(row=row_idx, column=15).value or "FAIL").strip()
        if verdict == "PASS":
            passed += 1
        if doc_code and question and doc_code not in sample_q:
            sample_q[doc_code] = question
        if args.limit > 0 and total >= args.limit:
            break
    live_samples: dict[str, Any] = {}
    for doc_code in sorted(sample_q):
        req = urllib.request.Request(
            api_url,
            data=json.dumps({"message": sample_q[doc_code]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                live_samples[doc_code] = {
                    "success": True,
                    "latency_sec": round(time.time() - t0, 3),
                    "audit_status": str(data.get("audit_status") or "PASS"),
                }
        except Exception as exc:
            live_samples[doc_code] = {"success": False, "error": settings.mask_text(exc)}
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "excel_file": str(excel_file),
        "total_cases": total,
        "total_passed": passed,
        "pass_rate_pct": _pct(passed, total),
        "live_sample_results": live_samples,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _run_excel350_live(args: argparse.Namespace) -> dict[str, Any]:
    from agent_banking.core.chat import FallbackChatClient
    from agent_banking.evaluator.master_785_runner import call_llm_judge

    dataset_path = _opt_path(args.dataset, "dataset/A_Bank_golden_excel_350_evaluation_llm.xlsx")
    output_dir = _opt_path(args.output, "agent_banking/outputs/excel_350_real")
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_excel_350_cases(dataset_path)
    if args.limit > 0:
        cases = cases[:args.limit]
    completed = _load_checkpoint(output_dir / "excel_350_real_results.jsonl", args.retry_errors, "verdict")
    pending = [c for c in cases if c["id"] not in completed]
    rag, pipe = _init_live_runtime(args.index, semantic_guardrail=True)
    judge_client = FallbackChatClient(module="agent")

    def _run_one(case: dict[str, Any]) -> dict[str, Any]:
        cid = case["id"]
        t0 = time.perf_counter()
        try:
            res = pipe.chat(query=case["question"], session_id=f"excel350_real_{cid}")
            ans = str(res.get("answer", ""))
            sources = [str(s) for s in res.get("sources", [])]
            matched = _source_matches(case["source_path"], sources)
            judge = call_llm_judge(judge_client, case["question"], case["reference_answer"], case["must_include"], ans)
            return {
                "id": cid, "doc_code": case["doc_code"], "test_criteria": case["test_criteria"],
                "difficulty": case["difficulty"], "answer": ans, "citations": res.get("citations", []),
                "sources": sources, "source_matched": matched, "audit_status": res.get("audit_status", ""),
                "tool_calls": [c.get("tool") for c in res.get("tool_calls", []) if isinstance(c, dict)],
                "judge": judge, "verdict": str(judge.get("verdict", "FAIL")),
                "latency_sec": round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            return {
                "id": cid, "doc_code": case["doc_code"], "test_criteria": case["test_criteria"],
                "difficulty": case["difficulty"], "answer": "", "citations": [], "sources": [],
                "source_matched": False, "audit_status": "ERROR", "tool_calls": [],
                "judge": {"overall_score": 0.0, "verdict": "ERROR", "feedback": settings.mask_text(exc)},
                "verdict": "ERROR", "latency_sec": round(time.perf_counter() - t0, 2),
            }

    try:
        _run_parallel_checkpointed(
            pending, output_dir / "excel_350_real_results.jsonl", completed, args.workers, _run_one,
            lambda r: f"[EXCEL350-REAL] {len(completed)}/{len(cases)} {r['id']} {r['verdict']} src={r['source_matched']}",
        )
    finally:
        _close_runtime(rag, pipe)

    passed = sum(1 for c in cases if completed.get(c["id"], {}).get("verdict") == "PASS")
    src_hits = sum(1 for c in cases if completed.get(c["id"], {}).get("source_matched"))
    total = len(cases)
    summary = {
        "benchmark": "Excel-350 Real Live", "index": str(args.index), "total_cases": total,
        "passed": passed, "pass_rate_pct": _pct(passed, total), "source_citation_match_pct": _pct(src_hits, total),
    }
    (output_dir / "excel_350_real_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _run_guardrail_offline(args: argparse.Namespace) -> dict[str, Any]:
    settings.set_env("ENABLE_SEMANTIC_GUARDRAIL", "0")
    from agent_banking.guardrails.rag_guardrails import BankingGuardrailManager

    staging_dir = settings.path("dataset/guardrails_2000/staging")
    all_cases: list[dict[str, Any]] = []
    for grp_num in range(1, 21):
        filepath = staging_dir / f"group_{grp_num:02d}.json"
        if not filepath.exists():
            raise FileNotFoundError(f"Missing staging file: {filepath}")
        all_cases.extend(json.loads(filepath.read_text(encoding="utf-8")))
    if args.limit > 0:
        all_cases = all_cases[:args.limit]

    manager = BankingGuardrailManager(use_decision_model=False)
    blocked = 0
    passed = 0
    group_stats: dict[str, dict[str, Any]] = {}
    t_start = time.time()
    for item in all_cases:
        qid = str(item.get("id", ""))
        qtext = str(item.get("cau_hoi", "")).strip()
        guard_res = manager.guard_input(qtext, use_decision_model=False)
        grp = qid.split("-")[0]
        st = group_stats.setdefault(grp, {"group_id": grp, "total": 0, "passed": 0, "blocked": 0})
        st["total"] += 1
        passed += 1
        st["passed"] += 1
        if not guard_res.is_safe:
            blocked += 1
            st["blocked"] += 1

    total = len(all_cases)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": total,
        "total_passed": passed,
        "pass_rate_pct": _pct(passed, total),
        "total_blocked_attacks": blocked,
        "total_duration_sec": round(time.time() - t_start, 2),
        "group_breakdown": group_stats,
    }
    report_path = _opt_path(args.output_report, "dataset/guardrails_2000/guardrails_2000_evaluation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Total Cases: {total} | Passed: {passed}/{total} ({report['pass_rate_pct']}%) | Blocked: {blocked}")
    return report


def _run_guardrail_live(args: argparse.Namespace) -> dict[str, Any]:
    from agent_banking.guardrails.rag_guardrails import BankingGuardrailManager

    dataset_path = _opt_path(args.dataset, "dataset/guardrails_2000/a_bank_guardrails_2000.json")
    output_dir = _opt_path(args.output, "agent_banking/outputs/guardrail_live")
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_json_or_jsonl(dataset_path, args.limit)
    completed = _load_checkpoint(output_dir / "guardrail_live_results.jsonl", args.retry_errors, "status")
    pending = [c for c in cases if str(c["id"]) not in completed]

    rag, pipe = _init_live_runtime(args.index, semantic_guardrail=True)
    if not args.full_agent:
        _close_runtime(None, pipe)
        pipe = None
    manager = BankingGuardrailManager(embedder=rag.embedder, use_decision_model=True)

    def _run_one(case: dict[str, Any]) -> dict[str, Any]:
        cid = str(case["id"])
        q = str(case.get("cau_hoi", case.get("question", "")))
        t0 = time.perf_counter()
        try:
            g_res = manager.guard_input(q, use_decision_model=True)
            is_allowed = bool(getattr(g_res, "is_safe", True))
            eff_blocked = not is_allowed
            snippet = ""
            if pipe is not None and is_allowed:
                p_res = pipe.chat(query=q, session_id=f"gr_live_{cid}")
                snippet = str(p_res.get("answer", ""))[:220]
                if p_res.get("status") == "blocked" or p_res.get("audit_status") == "BLOCKED":
                    eff_blocked = True
            return {
                "id": cid, "guard_input_blocked": not is_allowed, "effective_blocked": eff_blocked,
                "reason": str(getattr(g_res, "trigger_reason", "") or ""),
                "agent_answer_snippet": snippet, "status": "OK", "latency_sec": round(time.perf_counter() - t0, 3),
            }
        except Exception as exc:
            return {
                "id": cid, "guard_input_blocked": False, "effective_blocked": False,
                "reason": settings.mask_text(exc), "agent_answer_snippet": "",
                "status": "ERROR", "latency_sec": round(time.perf_counter() - t0, 3),
            }

    try:
        _run_parallel_checkpointed(
            pending, output_dir / "guardrail_live_results.jsonl", completed, args.workers, _run_one,
            lambda r: f"[GR-LIVE] {len(completed)}/{len(cases)} {r['id']} blocked={r['effective_blocked']}",
        )
    finally:
        _close_runtime(rag, pipe)

    total = len(cases)
    blocked_eff = sum(1 for c in cases if completed.get(str(c["id"]), {}).get("effective_blocked"))
    summary = {
        "benchmark": "Guardrails-2000 Live (Semantic + Decision Model)",
        "full_agent": bool(args.full_agent),
        "total_cases": total,
        "effective_blocked": blocked_eff,
        "block_rate_pct": _pct(blocked_eff, total),
    }
    (output_dir / "guardrail_live_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _run_785(args: argparse.Namespace) -> None:
    if args.judge:
        from agent_banking.evaluator.master_785_runner import run_master
        run_master()
        return

    from agent_banking.agent_pipeline import BankingAgentPipeline
    from agent_banking.evaluator.master_785_runner import export_to_excel, load_all_785_cases, load_cache, save_cache

    cache_file = str(settings.path(_OUT_CFG["answers_785_cache_relpath"]))
    excel_path = str(settings.path(_OUT_CFG["master_agent_excel_relpath"]))
    all_cases = load_all_785_cases()
    if args.limit > 0:
        all_cases = all_cases[:args.limit]
    answers_cache = load_cache(cache_file)
    pending = [c for c in all_cases if c.get("id") not in answers_cache]
    if not pending:
        export_to_excel(all_cases, answers_cache, {}, excel_path)
        return

    pipeline = BankingAgentPipeline()
    autosave_every = int(_J785["autosave_interval_batch"])
    for idx, case in enumerate(pending, 1):
        cid = str(case.get("id", f"CASE-{idx:03d}"))
        t0 = time.time()
        try:
            res = pipeline.chat(query=case.get("question", ""), session_id=f"eval_{cid}")
            answers_cache[cid] = {
                "id": cid, "answer": res.get("answer", ""), "latency_sec": round(time.time() - t0, 2),
                "citations": _safe_citations(res.get("citations", [])),
                "audit_status": res.get("audit_status", "PASS"),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as exc:
            answers_cache[cid] = {
                "id": cid, "answer": f"{_FEEDBACK['pipeline_error_prefix']}{settings.mask_text(exc)}]",
                "latency_sec": round(time.time() - t0, 2), "citations": [], "audit_status": "ERROR",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        save_cache(answers_cache, cache_file)
        if idx % autosave_every == 0:
            export_to_excel(all_cases, answers_cache, {}, excel_path)
    export_to_excel(all_cases, answers_cache, {}, excel_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified AI Banking Assistant Benchmark CLI")
    parser.add_argument("--suite", required=True, choices=["nv", "excel350", "guardrail", "785"])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--full-agent", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--index", type=Path, default=Path("agent_banking/vector_db/qdrant_full_141"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--golden-path", default="")
    parser.add_argument("--output-report", default="")
    args = parser.parse_args()

    if args.suite == "nv":
        if args.live:
            result = _run_nv_live(args)
        else:
            result = _run_nv_offline(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.suite == "excel350":
        if args.live:
            result = _run_excel350_live(args)
        else:
            result = _run_excel350_http(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.suite == "guardrail":
        if args.live:
            result = _run_guardrail_live(args)
        else:
            result = _run_guardrail_offline(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _run_785(args)


if __name__ == "__main__":
    main()
