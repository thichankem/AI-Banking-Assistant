# -*- coding: utf-8 -*-
"""
Banking API Tools (Digital Banking Business Toolset v4.0)
======================================================================
Provides execution tools for AI Agents, driven by gitignored YAML/prompt configs:
1. get_interest_rates: Deposit interest rates schedule.
2. get_foreign_exchange_rates: Foreign exchange rates today.
3. calculate_savings_profit: Automated savings profit calculator.
4. calculate_loan_amortization: Declining balance loan amortization schedule.
5. check_biometric_compliance_qd2345: Biometric compliance under Decision 2345 & Circular 50.
6. create_support_ticket: Create support ticket for urgent incidents.
7. parse_vietnamese_financial_params: Parse Vietnamese financial parameters.
8. check_complain_count: Track complaint counts & suggest human escalation.
9. transfer_to_agent: Live Agent handoff during business hours.
10. rate_agent_csat: Record CSAT ratings 1-5 stars.
11. deflect_competitor_comparison: Deflect competitor comparison inquiries.

RULES:
- 0% REGEX LAW: Absolutely no regex or re library imports.
- ZERO TERNARY LAW: Explicit if/else only.
"""

import datetime
import math
import time
import unicodedata
from decimal import Decimal

from agent_banking.config.settings import settings
from agent_banking.core.numeric_tokens import (
    has_foreign_currency,
    is_negative_number,
    numeric_words,
    parse_localized_number,
    split_numeric_unit,
    strip_numeric_punctuation,
    vnd_multiplier,
)
from agent_banking.core.operations import support_draft
from agent_banking.core.search_text import search_key

COMPETITOR_DEFLECTION_DIRECTIVE = settings.prompt("tools.deflect_competitor")
TOOL_TEMPLATES = settings.prompt_data("tools.templates")
_DATA = settings.get("tools.banking_data")
_PARSER_RULES = settings.get("tools.query_rules.financial_param_parser", {})


def _finite_number(value) -> bool:
    """Return True if value is an int or float representing a finite number (excluding bool)."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def get_interest_rates(deposit_type: str = "vnd") -> dict:
    """Return the deposit interest rates used in the simulation."""
    cfg = _DATA["interest_rates"]
    dep_type = deposit_type.strip().lower()
    if dep_type in cfg["vnd_aliases"]:
        return {
            "status": "success",
            "currency": cfg["vnd_currency"],
            "effective_date": cfg["effective_date"],
            "bank": cfg["bank"],
            "interest_rates": [dict(row) for row in cfg["vnd_rates"]],
            "disclaimer": TOOL_TEMPLATES["interest_rates_vnd_disclaimer"]
        }
    return {
        "status": "success",
        "currency": cfg["usd_currency"],
        "effective_date": cfg["effective_date"],
        "bank": cfg["bank"],
        "interest_rates": [dict(row) for row in cfg["usd_rates"]],
        "disclaimer": TOOL_TEMPLATES["interest_rates_usd_disclaimer"]
    }


def get_foreign_exchange_rates(currency: str = "USD") -> dict:
    """Return the foreign exchange rates used in the simulation."""
    cfg = _DATA["foreign_exchange_rates"]
    curr = currency.strip().upper()
    rate_table = {code: dict(vals) for code, vals in cfg["rates"].items()}

    if curr in rate_table:
        selected_rate = {curr: rate_table[curr]}
    else:
        selected_rate = rate_table

    return {
        "status": "success",
        "effective_date": cfg["effective_date"],
        "bank": cfg["bank"],
        "rates": selected_rate,
        "note": TOOL_TEMPLATES["fx_rates_note"]
    }


def calculate_savings_profit(amount_vnd: float, term_months: int) -> dict:
    """
    Calculate estimated savings profit and total maturity balance.
    Formula: Interest = Deposit amount * Rate (%/year) * (Months / 12)
    """
    if not _finite_number(amount_vnd) or amount_vnd <= 0:
        return {
            "status": "ERROR",
            "message": TOOL_TEMPLATES["savings_amount_error"]
        }

    if type(term_months) is not int or term_months <= 0 or not _finite_number(term_months):
        return {
            "status": "ERROR",
            "message": "Deposit term must be a positive integer number of months.",
        }

    sav_cfg = _DATA["savings_profit"]
    rate = float(sav_cfg["default_rate_percent"])
    for tier in sav_cfg["tiers"]:
        if term_months < int(tier["max_term_months"]):
            rate = float(tier["rate_percent"])
            break

    interest_earned = amount_vnd * (rate / 100.0) * (term_months / 12.0)
    total_received = amount_vnd + interest_earned
    if not _finite_number(interest_earned) or not _finite_number(total_received):
        return {"status": "ERROR", "message": "Calculated value exceeds the supported numeric range."}

    return {
        "status": "SUCCESS",
        "principal_amount_vnd": round(amount_vnd, 0),
        "term_months": term_months,
        "applicable_rate_percent": rate,
        "interest_earned_vnd": round(interest_earned, 0),
        "total_at_maturity_vnd": round(total_received, 0),
        "formatted_summary": TOOL_TEMPLATES["savings_summary"].format(
            amount_vnd=amount_vnd,
            term_months=term_months,
            rate=rate,
            interest_earned=interest_earned,
            total_received=total_received
        )
    }


def calculate_loan_amortization(
    principal_vnd: float,
    annual_rate_percent: float,
    term_months: int
) -> dict:
    """
    Calculate loan repayment schedule using declining balance amortization method.
    """
    if not _finite_number(principal_vnd) or principal_vnd <= 0:
        return {
            "status": "ERROR",
            "message": TOOL_TEMPLATES["loan_principal_error"]
        }

    if type(term_months) is not int or term_months <= 0 or not _finite_number(term_months):
        return {
            "status": "ERROR",
            "message": TOOL_TEMPLATES["loan_term_error"]
        }

    if not _finite_number(annual_rate_percent) or annual_rate_percent < 0:
        return {"status": "ERROR", "message": "Annual interest rate must be a finite number greater than or equal to 0."}

    preview_months = int(_DATA["loan_amortization"]["preview_leading_months"])
    monthly_principal = principal_vnd / float(term_months)
    monthly_rate = (annual_rate_percent / 100.0) / 12.0

    # Opening balances form an arithmetic series. Compute the total directly
    # and materialize only the sample requested by the output contract.
    total_interest = principal_vnd * monthly_rate * ((term_months + 1) / 2)
    total_payable = principal_vnd + total_interest
    if not _finite_number(total_interest) or not _finite_number(total_payable):
        return {"status": "ERROR", "message": "Calculated value exceeds the supported numeric range."}
    schedule_preview = []
    sample_months = list(range(1, min(preview_months, term_months) + 1))
    if term_months > preview_months:
        sample_months.append(term_months)
    for month_idx in sample_months:
        remaining_balance = principal_vnd * ((term_months - month_idx + 1) / term_months)
        interest_for_month = remaining_balance * monthly_rate
        total_payment_for_month = monthly_principal + interest_for_month
        schedule_preview.append({
            "month": month_idx,
            "opening_balance_vnd": round(remaining_balance, 0),
            "principal_payment_vnd": round(monthly_principal, 0),
            "interest_payment_vnd": round(interest_for_month, 0),
            "total_monthly_payment_vnd": round(total_payment_for_month, 0)
        })
    first_month_payment = 0.0
    if len(schedule_preview) > 0:
        first_month_payment = schedule_preview[0]["total_monthly_payment_vnd"]

    return {
        "status": "SUCCESS",
        "calculation_method": TOOL_TEMPLATES["loan_calculation_method"],
        "principal_vnd": round(principal_vnd, 0),
        "annual_rate_percent": annual_rate_percent,
        "term_months": term_months,
        "first_month_payment_vnd": first_month_payment,
        "total_interest_vnd": round(total_interest, 0),
        "total_payable_vnd": round(total_payable, 0),
        "schedule_sample": schedule_preview
    }


def check_biometric_compliance_qd2345(
    single_tx_amount_vnd: float,
    daily_cumulative_amount_vnd: float,
    is_first_time_new_device: bool,
    has_verified_chip_cccd: bool
) -> dict:
    """
    Evaluate biometric authentication requirements under Decision 2345 & Circular 50.
    """
    cfg = _DATA["biometric_qd2345"]
    single_threshold = float(cfg["single_tx_threshold_vnd"])
    daily_threshold = float(cfg["daily_cumulative_threshold_vnd"])
    requires_biometric = False
    reasons = []

    if is_first_time_new_device is True:
        requires_biometric = True
        reasons.append(TOOL_TEMPLATES["qd2345_reason_new_device"])

    if single_tx_amount_vnd > single_threshold:
        requires_biometric = True
        reasons.append(TOOL_TEMPLATES["qd2345_reason_single_tx"])

    if daily_cumulative_amount_vnd > daily_threshold:
        requires_biometric = True
        reasons.append(TOOL_TEMPLATES["qd2345_reason_daily_cumulative"])

    can_proceed_immediately = True
    action_required = TOOL_TEMPLATES["qd2345_action_normal_otp"]

    if requires_biometric is True:
        if has_verified_chip_cccd is True:
            can_proceed_immediately = True
            action_required = TOOL_TEMPLATES["qd2345_action_facepay_otp"]
        else:
            can_proceed_immediately = False
            action_required = TOOL_TEMPLATES["qd2345_action_blocked_cccd"]

    return {
        "status": "SUCCESS",
        "regulation_reference": cfg["regulation_reference"],
        "single_tx_amount_vnd": round(single_tx_amount_vnd, 0),
        "daily_cumulative_amount_vnd": round(daily_cumulative_amount_vnd, 0),
        "requires_biometric": requires_biometric,
        "has_verified_chip_cccd": has_verified_chip_cccd,
        "can_proceed_immediately": can_proceed_immediately,
        "trigger_reasons": reasons,
        "mandatory_action": action_required
    }


def create_support_ticket(
    customer_name: str,
    issue_type: str,
    description: str,
    priority: str = "NORMAL"
) -> dict:
    """Prepare a customer-confirmed form or return a demo ticket."""
    cfg = _DATA["support_ticket"]
    clean_priority = priority.strip().upper()
    if clean_priority not in cfg["allowed_priorities"]:
        clean_priority = cfg["default_priority"]

    result = {
        "customer_name": customer_name.strip(),
        "issue_type": issue_type.strip(),
        "description": description.strip(),
        "priority": clean_priority,
        "emergency_hotline": cfg["emergency_hotline"],
    }
    draft = support_draft.get()
    if draft is not None:
        draft.update(issue_type=result["issue_type"], description=result["description"])
        return {
            **result, "status": "draft", "ticket_id": "", "created_at": "",
            "message": "Draft prepared. Open the Support panel to review the details and submit it.",
        }
    ticket_id = f"{cfg['ticket_id_prefix']}{int(time.time())}"
    return {
        **result, "status": "created", "ticket_id": ticket_id,
        "created_at": datetime.datetime.now().strftime(cfg["timestamp_format"]),
        "message": TOOL_TEMPLATES["support_ticket_created_message"].format(ticket_id=ticket_id),
    }


def _clean_token_number_str(token: str) -> str:
    """Strip configured numeric punctuation and dots from a numeric token string."""
    return strip_numeric_punctuation(token, _PARSER_RULES["strip_punctuation"] + ".")


def _parse_float_or_int(tok: str, *, prefer_decimal: bool = False) -> float | None:
    """Parse a localized numeric token after stripping leading '+' and trailing '%'."""
    number = tok.strip().removeprefix("+").removesuffix("%")
    return parse_localized_number(number, prefer_decimal=prefer_decimal)


def _annual_rate_period(words, start, month_tokens, year_tokens):
    """Return annual periods, the first token after the qualifier, and any issue."""
    if start >= len(words) or words[start] not in ("/", "mỗi", "moi", "một", "mot"):
        return Decimal(1), start, None
    index = start + 1
    count = 1
    if index < len(words):
        stated_count = _parse_float_or_int(words[index], prefer_decimal=True)
        if stated_count is not None:
            count = stated_count
            index += 1
        elif words[index] in ("một", "mot"):
            index += 1
    if index >= len(words) or count <= 0:
        return Decimal(1), index, "unsupported_period"
    unit = words[index]
    if unit in month_tokens:
        return Decimal(12) / Decimal(str(count)), index + 1, None
    if unit in year_tokens:
        return Decimal(1) / Decimal(str(count)), index + 1, None
    if unit in ("quý", "quí", "quy", "qui"):
        return Decimal(4) / Decimal(str(count)), index + 1, None
    return Decimal(1), index + 1, "unsupported_period"


_RANGE_DASHES = ("-", "–", "—", "−", "﹣", "－")
_RANGE_MARKERS = (*_RANGE_DASHES, "đến", "tới", "den", "toi")
_IDENTIFIER_LABELS = (
    "so tai khoan", "so the", "so dien thoai", "ma giao dich", "ma otp", "ma khach hang",
    "ma xac thuc", "cccd", "cmnd", "stk", "sdt",
)


def _financial_words(text):
    """Tokenize text into words, splitting numeric range dashes and attached units."""
    words = []
    range_units = {*_PARSER_RULES["month_tokens"], *_PARSER_RULES["year_tokens"], "%"}
    for token in numeric_words(text, _PARSER_RULES["strip_punctuation"] + ".", keep_slash=True):
        # Split a dash only when it has numeric endpoints. A leading dash
        # without a left endpoint remains the sign of the number.
        for dash in _RANGE_DASHES:
            left, marker, right = token.partition(dash)
            if not marker:
                continue
            left_number, left_unit = split_numeric_unit(left)
            right_number, _ = split_numeric_unit(right)
            if (not left and words and _parse_float_or_int(words[-1]) is not None
                    and _parse_float_or_int(right_number) is not None):
                words.append(marker)
                token = right
                break
            if (_parse_float_or_int(left_number) is not None
                    and (not left_unit or vnd_multiplier(left_unit) or left_unit in range_units)
                    and (not right or _parse_float_or_int(right_number) is not None)
                    and not any(other in right for other in _RANGE_DASHES)):
                words.append(left_number)
                if left_unit:
                    words.append(left_unit)
                words.append(marker)
                token = right
                break
        number, unit = split_numeric_unit(token)
        if number and unit and not unit.startswith(_RANGE_DASHES + ("+",)):
            words.extend((number, unit))
        elif token:
            words.append(token)
    return words


def _has_range_start(words, index, units):
    """Return True when the token before index starts a numeric range separated by a marker."""
    if index < 2 or words[index - 1] not in _RANGE_MARKERS:
        return False
    start = index - 2
    if start > 0 and words[start] in units:
        start -= 1
    return _parse_float_or_int(words[start]) is not None


def parse_vietnamese_financial_params(query: str) -> dict:
    """
    Extract Vietnamese financial parameters (0% Regex Law, Zero Ternary).
    Extracts principal/amount, term, interest percentage, device status, and chip CCCD status.
    """
    cleaned_q = unicodedata.normalize("NFC", query).lower()
    words = _financial_words(cleaned_q)

    amounts_found = []
    rate_values = set()
    term_values = []
    parameter_issues = {}
    last_year_term_end = -1
    rate_period_end = 0
    last_amount_end = 0
    foreign_amount_seen = False

    percent_tokens = _PARSER_RULES["percent_tokens"]
    year_tokens = _PARSER_RULES["year_tokens"]
    month_tokens = _PARSER_RULES["month_tokens"]
    amount_multipliers = _PARSER_RULES["amount_multipliers"]
    min_raw_amount = float(_PARSER_RULES["min_raw_amount_vnd"])
    ctx_window = int(_PARSER_RULES["context_window_words"])

    for i in range(len(words)):
        if i < rate_period_end:
            continue
        clean_tok = words[i]
        negative = is_negative_number(words, i)
        number = clean_tok
        if number.startswith(("-", "−", "﹣", "－")):
            number = number[1:]

        # 1. Parse rate percentage
        if i + 1 < len(words):
            percent_phrase = " ".join(words[i + 1:i + 3])
            if words[i + 1] in percent_tokens or percent_phrase in percent_tokens:
                num = _parse_float_or_int(number, prefer_decimal=True)
                if num is not None:
                    period_start = i + 2
                    if percent_phrase in percent_tokens:
                        period_start = i + 3
                    multiplier, rate_period_end, issue = _annual_rate_period(words, period_start, month_tokens, year_tokens)
                    if _has_range_start(words, i, percent_tokens):
                        parameter_issues["annual_rate_percent"] = "ambiguous"
                    elif negative:
                        parameter_issues["annual_rate_percent"] = "negative_value"
                    elif issue:
                        parameter_issues["annual_rate_percent"] = issue
                    else:
                        rate_values.add(float(Decimal(str(num)) * multiplier))
                    continue

        # 2. Parse term (months / years)
        if i + 1 < len(words):
            next_clean = _clean_token_number_str(words[i + 1])
            if next_clean in year_tokens or next_clean in month_tokens:
                num = _parse_float_or_int(number, prefer_decimal=True)
                if num is not None:
                    months = Decimal(str(num))
                    if next_clean in year_tokens:
                        months *= 12
                    if _has_range_start(words, i, (*month_tokens, *year_tokens)):
                        parameter_issues["term_months"] = "ambiguous"
                    elif negative or months <= 0 or months != int(months):
                        parameter_issues["term_months"] = "invalid_term"
                    elif next_clean in year_tokens:
                        term_values.append(int(months))
                        last_year_term_end = i + 2
                    else:
                        if last_year_term_end >= 0 and (
                            i == last_year_term_end or (i == last_year_term_end + 1 and words[i - 1] in ("và", "va"))
                        ):
                            term_values[-1] += int(months)
                        else:
                            term_values.append(int(months))
                        last_year_term_end = -1
                continue

        # 3. Parse monetary amounts
        num = _parse_float_or_int(number)
        if num is not None:
            if has_foreign_currency(words, i):
                foreign_amount_seen = True
                continue
            multiplier = 0
            end = i + 1
            if i + 1 < len(words):
                next_clean = _clean_token_number_str(words[i + 1])
                multiplier = vnd_multiplier(next_clean)
                for rule in amount_multipliers:
                    if next_clean in rule["tokens"]:
                        multiplier = rule["multiplier"]
                        break
                if multiplier:
                    end += 1
            if not multiplier and i > 0 and vnd_multiplier(words[i - 1]) == 1:
                multiplier = 1
            if multiplier or num >= min_raw_amount:
                if not multiplier:
                    context = search_key(" ".join(words[max(0, i - ctx_window):i]))
                    context = context.removesuffix(" la").removesuffix(" so")
                    if any((" " + context).endswith(" " + label) for label in _IDENTIFIER_LABELS):
                        continue
                if (i > 1 and words[i - 1] in _RANGE_MARKERS
                        and (_parse_float_or_int(words[i - 2]) is not None
                             or i > 2 and vnd_multiplier(words[i - 2])
                             and _parse_float_or_int(words[i - 3]) is not None)):
                    parameter_issues["amount_vnd"] = "ambiguous"
                elif negative or num == 0:
                    parameter_issues["amount_vnd"] = "invalid_amount"
                    continue
                if not multiplier:
                    multiplier = 1
                total_val = float(Decimal(str(num)) * Decimal(str(multiplier)))
                start_context = max(last_amount_end, i - ctx_window)
                context_prev = " ".join(words[start_context:i])
                amounts_found.append((total_val, context_prev))
                last_amount_end = end

    # Allocate single vs daily cumulative amounts
    daily_kws = _PARSER_RULES["daily_context_keywords"]
    simple_amounts = set()
    daily_amounts = set()
    for value, context in amounts_found:
        if any(f" {keyword} " in f" {context} " for keyword in daily_kws):
            daily_amounts.add(value)
        else:
            simple_amounts.add(value)

    if len(simple_amounts) > 1 or len(daily_amounts) > 1:
        parameter_issues["amount_vnd"] = "ambiguous"
    elif not amounts_found and foreign_amount_seen:
        parameter_issues.setdefault("amount_vnd", "foreign_currency")
    if len(set(term_values)) > 1:
        parameter_issues["term_months"] = "ambiguous"
    if len(rate_values) > 1:
        parameter_issues["annual_rate_percent"] = "ambiguous"

    single_tx_amount_vnd = 0.0
    daily_cumulative_amount_vnd = 0.0
    if "amount_vnd" not in parameter_issues:
        if len(simple_amounts) == 1:
            single_tx_amount_vnd = next(iter(simple_amounts))
        if len(daily_amounts) == 1:
            daily_cumulative_amount_vnd = next(iter(daily_amounts))
        elif not daily_amounts:
            daily_cumulative_amount_vnd = single_tx_amount_vnd
    extracted = {
        "amount_vnd": single_tx_amount_vnd or daily_cumulative_amount_vnd,
        "term_months": next(iter(term_values), 0),
        "annual_rate_percent": next(iter(rate_values), 0.0),
    }
    detected_fields = set()
    if amounts_found:
        detected_fields.add("amount_vnd")
    if term_values:
        detected_fields.add("term_months")
    if rate_values:
        detected_fields.add("annual_rate_percent")
    for field in parameter_issues:
        extracted[field] = 0
        detected_fields.discard(field)

    # Detect new device activation
    is_first_time_new_device = False
    for dkw in _PARSER_RULES["new_device_keywords"]:
        if dkw in cleaned_q:
            is_first_time_new_device = True
            break

    # Detect chip CCCD verification status
    has_verified_chip_cccd = True
    for ncm in _PARSER_RULES["no_cccd_keywords"]:
        if ncm in cleaned_q:
            has_verified_chip_cccd = False
            break

    # Biometric requirement evaluation under Decision 2345
    qd_cfg = _DATA["biometric_qd2345"]
    requires_biometric = False
    if is_first_time_new_device is True:
        requires_biometric = True
    if max(simple_amounts, default=0) > float(qd_cfg["single_tx_threshold_vnd"]):
        requires_biometric = True
    if max(daily_amounts | simple_amounts, default=0) > float(qd_cfg["daily_cumulative_threshold_vnd"]):
        requires_biometric = True

    return {
        **extracted,
        "single_tx_amount_vnd": single_tx_amount_vnd,
        "daily_cumulative_amount_vnd": daily_cumulative_amount_vnd,
        "detected_fields": sorted(detected_fields),
        "parameter_issues": parameter_issues,
        "is_first_time_new_device": is_first_time_new_device,
        "has_verified_chip_cccd": has_verified_chip_cccd,
        "requires_biometric": requires_biometric
    }


def check_complain_count(complain_count: int = 0) -> dict:
    """Track complaint counts and suggest human agent escalation at threshold."""
    threshold = int(_DATA["complain_escalation"]["escalation_threshold"])
    updated_count = int(complain_count) + 1
    escalate_to_human = False
    if updated_count >= threshold:
        escalate_to_human = True

    if escalate_to_human:
        message = TOOL_TEMPLATES["complain_escalate_message"]
    else:
        message = TOOL_TEMPLATES["complain_standard_message"]

    return {
        "status": "success",
        "previous_count": complain_count,
        "complain_count": updated_count,
        "escalate_to_human": escalate_to_human,
        "message": message
    }


def transfer_to_agent(
    business_process: str = "request_human_agent",
    customer_segment: str = "individual"
) -> dict:
    """Transfer session to Live Agent based on operating hours."""
    cfg = _DATA["transfer_to_agent"]
    now_vn = datetime.datetime.now()
    current_hour = now_vn.hour

    is_working_hour = False
    if current_hour >= int(cfg["working_hour_start"]) and current_hour < int(cfg["working_hour_end"]):
        is_working_hour = True

    queue_name = cfg["individual_queue"]
    if customer_segment.lower() in cfg["corporate_aliases"]:
        queue_name = cfg["corporate_queue"]

    if is_working_hour:
        handoff_status = "queued"
        customer_notice = TOOL_TEMPLATES["transfer_queued_notice"]
    else:
        handoff_status = "offline_hours"
        customer_notice = TOOL_TEMPLATES["transfer_offline_notice"]

    return {
        "status": "success",
        "handoff_status": handoff_status,
        "is_working_hour": is_working_hour,
        "business_process": business_process,
        "customer_segment": customer_segment,
        "target_queue": queue_name,
        "hotline": cfg["hotline"],
        "customer_notice": customer_notice
    }


def rate_agent_csat(
    rating_score: int,
    user_message: str = "",
    channel: str = "web"
) -> dict:
    """Record customer CSAT rating from 1 to 5 stars."""
    cfg = _DATA["csat"]
    min_score = int(cfg["min_score"])
    max_score = int(cfg["max_score"])
    score = int(rating_score)
    if score < min_score:
        score = min_score
    if score > max_score:
        score = max_score

    feedback_map = TOOL_TEMPLATES["csat_feedback_map"]
    default_feedback = TOOL_TEMPLATES["csat_default_feedback"]
    if score in feedback_map:
        response_text = feedback_map[score]
    elif str(score) in feedback_map:
        response_text = feedback_map[str(score)]
    else:
        response_text = default_feedback

    return {
        "status": "success",
        "rating_score": score,
        "comment": user_message,
        "channel": channel,
        "final_answer": response_text
    }


def deflect_competitor_comparison(
    competitor_name: str = "",
    query: str = ""
) -> dict:
    """Deflect competitor comparison queries with bank strength highlights."""
    cfg = _DATA["competitor_deflection"]
    return {
        "status": "success",
        "strategy": cfg["strategy"],
        "directive": COMPETITOR_DEFLECTION_DIRECTIVE,
        "competitor_mentioned": competitor_name,
        "original_query": query
    }
