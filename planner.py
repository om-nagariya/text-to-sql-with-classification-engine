"""Deterministic planning first, optional model-assisted interpretation second."""

import re
from typing import Any, Dict, Optional

from database import (
    build_query_preview,
    find_department_name,
    get_schema_context,
)

_AVERAGE_PATTERN = re.compile(
    r"^(?:what(?:\s+is|'s)\s+)?(?:the\s+)?(?:average|avg)\s+salary"
    r"(?:\s+of\s+employees)?\s+(?:in|for)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_AVERAGE_WORDS = re.compile(r"\b(?:average|avg)\s+salary\b", re.IGNORECASE)
_EMPLOYEE_TERM = r"(?:employees?|empolyees?|staff|people|persons?|workers?)"
_EMPLOYEE_MENTION = re.compile(rf"\b{_EMPLOYEE_TERM}\b", re.IGNORECASE)
_SINGULAR_EMPLOYEE = re.compile(
    r"\b(?:employee|empolyee|person|worker)\b", re.IGNORECASE
)
_TOP_EMPLOYEES = re.compile(rf"\btop\b.*\b{_EMPLOYEE_TERM}\b", re.IGNORECASE)
_RANKING_WORD = re.compile(
    r"\b(?:top|highest|best[- ]paid|most|rank|ranking)\b", re.IGNORECASE
)
_SALARY_WORD = re.compile(
    r"\b(?:salary|salaries|paid|salaried|pay|earning|compensation)\b",
    re.IGNORECASE,
)
_SALARY_RANKING_PHRASE = re.compile(
    r"\b(?:salary|salaries|highest[- ]salary)\s+rank(?:ed|ing)?\b",
    re.IGNORECASE,
)

_LIST_EMPLOYEES = re.compile(
    r"^(?:show|list)(?:\s+me)?\s+(?:the\s+)?employees\s+(?:in|from)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_COUNT_EMPLOYEES_IN = re.compile(
    r"^(?:how many employees (?:work|are) in|count employees in)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_COUNT_BY_DEPARTMENT = re.compile(
    r"^(?:count (?:the )?employees? by department|how many employees per department|"
    r"how many employees are in each department|employee counts? by department|"
    r"show (?:the )?employee count by department)\s*[?.!]*$",
    re.IGNORECASE,
)


def _clarification(message: str, kind: str, original_question: str) -> Dict[str, Any]:
    return {
        "status": "needs_clarification",
        "message": message,
        "pending": {"kind": kind, "original_question": original_question},
    }


def _unsupported(message: str) -> Dict[str, Any]:
    return {"status": "unsupported", "message": message}


def _is_salary_ranking(question: str) -> bool:
    return bool(
        (_EMPLOYEE_MENTION.search(question) or _SALARY_RANKING_PHRASE.search(question))
        and _RANKING_WORD.search(question)
        and _SALARY_WORD.search(question)
    )


def _ranking_limit(question: str) -> Optional[int]:
    explicit_limit = re.search(
        r"\btop\s+(\d+)\b|\b(\d+)\s+(?=(?:top|highest|best[- ]paid)\b)",
        question,
        re.IGNORECASE,
    )
    if explicit_limit:
        return int(explicit_limit.group(1) or explicit_limit.group(2))
    if _SINGULAR_EMPLOYEE.search(question):
        return 1
    return None


def _ready(
    operation: str,
    department: Optional[str] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    plan = {"operation": operation}
    if department is not None:
        canonical = find_department_name(department)
        if canonical is None:
            return _unsupported(
                f"I can't find a department named {department!r} in the database schema."
            )
        plan["department"] = canonical
    if limit is not None:
        plan["limit"] = limit

    try:
        preview = build_query_preview(plan)
        if plan.get("limit") is not None and preview["limit"] is not None:
            # Keep the visible plan consistent with the clamped SQL parameter.
            plan["limit"] = preview["limit"]
    except ValueError as error:
        return _unsupported(str(error))

    descriptions = {
        "average_salary_by_department": f"Average salary in {plan['department']}",
        "top_employees_by_salary": "Employees ranked by highest salary",
        "list_employees_by_department": f"Employees in {plan['department']}",
        "employee_count_in_department": f"Employee count in {plan['department']}",
        "employee_count_by_department": "Employee count by department",
    }
    return {
        "status": "ready",
        "summary": descriptions[operation],
        "plan": plan,
        "sql": preview["sql"],
        "parameters": preview["parameters"],
    }


def _plan_deterministically(question: str) -> Dict[str, Any]:
    normalized = " ".join(question.split())
    if not normalized:
        return _unsupported("Enter a question.")

    if _is_salary_ranking(normalized):
        return _ready(
            "top_employees_by_salary",
            limit=_ranking_limit(normalized),
        )

    if _TOP_EMPLOYEES.search(normalized):
        return _clarification(
            "What should 'top' mean? The current sample supports ranking by salary. "
            "Do you mean highest salary?",
            "top_metric",
            question,
        )

    match = _AVERAGE_PATTERN.fullmatch(normalized)
    if match:
        department = match.group(1).strip().strip("?.! ")
        if not department:
            return _clarification(
                "Which department should I use?",
                "average_department",
                question,
            )
        return _ready("average_salary_by_department", department=department)

    if _AVERAGE_WORDS.search(normalized):
        return _clarification(
            "Which department should I use? This prototype averages one department at a time.",
            "average_department",
            question,
        )

    match = _LIST_EMPLOYEES.fullmatch(normalized)
    if match:
        department = match.group(1).strip().strip("?.! ")
        return _ready(
            "list_employees_by_department",
            department=department,
        )

    match = _COUNT_EMPLOYEES_IN.fullmatch(normalized)
    if match:
        department = match.group(1).strip().strip("?.! ")
        return _ready(
            "employee_count_in_department",
            department=department,
        )

    if _COUNT_BY_DEPARTMENT.fullmatch(normalized):
        return _ready("employee_count_by_department")

    return _unsupported(
        "This prototype supports average salary, employee lists, employee counts, "
        "and highest-salary ranking."
    )


def _plan_from_model(draft: Dict[str, Any], question: str) -> Dict[str, Any]:
    intent = draft.get("intent")
    department = draft.get("department")
    metric = (draft.get("metric") or "").strip().casefold()

    if intent == "unsupported":
        return _unsupported("The request is outside the supported sample schema.")

    if intent == "top_employees":
        if draft.get("needs_clarification") or metric not in {"salary", "highest salary"}:
            return _clarification(
                "What should 'top' mean? The current sample supports ranking by salary. "
                "Do you mean highest salary?",
                "top_metric",
                question,
            )
        model_limit = draft.get("limit")
        if model_limit is None:
            model_limit = _ranking_limit(question)
        return _ready("top_employees_by_salary", limit=model_limit)

    if intent == "average_salary":
        if draft.get("needs_clarification") or not department:
            return _clarification(
                "Which department should I use? This prototype averages one department at a time.",
                "average_department",
                question,
            )
        return _ready(
            "average_salary_by_department",
            department=department,
        )

    if intent == "list_employees":
        if not department:
            return _clarification(
                "Which department should I list?",
                "list_department",
                question,
            )
        return _ready(
            "list_employees_by_department",
            department=department,
            limit=draft.get("limit"),
        )

    if intent == "employee_count_in_department":
        if not department:
            return _clarification(
                "Which department should I count?",
                "count_department",
                question,
            )
        return _ready(
            "employee_count_in_department",
            department=department,
        )

    if intent == "employee_count_by_department":
        return _ready(
            "employee_count_by_department",
            limit=draft.get("limit"),
        )

    if draft.get("needs_clarification"):
        return _clarification(
            "Which department or measure should I use?",
            "generic",
            question,
        )
    return _unsupported("The request is outside the supported sample schema.")


def plan_question(question: str, use_llm: bool = False) -> Dict[str, Any]:
    """Return a validated plan; the model is never allowed to write SQL."""
    deterministic = _plan_deterministically(question)
    if not use_llm or deterministic["status"] != "unsupported":
        # Keep clear rules and explicit clarifications authoritative. Ask the
        # model only to interpret paraphrases the deterministic planner missed.
        return deterministic

    try:
        from llm_interpreter import interpret_question

        draft = interpret_question(question, get_schema_context())
        return _plan_from_model(draft, question)
    except Exception:
        fallback = _plan_deterministically(question)
        fallback["notice"] = (
            "LLM interpretation was unavailable; deterministic rules were used."
        )
        return fallback
