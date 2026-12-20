"""Conversation state for pending clarifications and confirmed choices."""

from hashlib import sha256
import re
from typing import Any, Dict

from database import (
    build_query_preview,
    get_available_departments,
    get_schema_context,
)
from planner import plan_question, resolve_department

_LIMITED_OPERATIONS = {
    "top_employees_by_salary",
    "lowest_employees_by_salary",
    "list_employees_by_department",
    "employee_count_by_department",
}


def new_conversation_state(schema_context: str | None = None) -> Dict[str, Any]:
    context = schema_context if schema_context is not None else get_schema_context()
    schema_signature = sha256(context.encode("utf-8")).hexdigest()[:12]
    return {
        "goal": None,
        "confirmed_choices": {},
        "defaults": {"result_limit": 10},
        "pending": None,
        "schema_signature": schema_signature,
        "last_sql": None,
        "last_result_summary": None,
        "history": [],
    }


MAX_HISTORY_TURNS = 10


def append_turn(state: Dict[str, Any], role: str, content: str) -> None:
    """Append a short conversation turn while keeping history bounded."""
    _ensure_conversation_state(state)
    cleaned = " ".join(str(content or "").split())
    if not cleaned:
        return
    state["history"].append({"role": role, "content": cleaned[:600]})
    if len(state["history"]) > MAX_HISTORY_TURNS:
        state["history"] = state["history"][-MAX_HISTORY_TURNS:]


def format_conversation_context(state: Dict[str, Any], max_turns: int = 6) -> str:
    """Render concise recent context (no DB rows) for clarification follow-ups."""
    _ensure_conversation_state(state)
    parts: list[str] = []
    if state.get("confirmed_choices"):
        choices = ", ".join(f"{k}={v}" for k, v in state["confirmed_choices"].items())
        parts.append(f"Confirmed choices: {choices}")
    pending = state.get("pending")
    if isinstance(pending, dict):
        if pending.get("original_question"):
            parts.append(f"Original question awaiting clarification: {pending['original_question']}")
        if pending.get("clarification_question"):
            parts.append(f"Pending clarification asked: {pending['clarification_question']}")
    recent = state["history"][-max_turns:] if max_turns > 0 else []
    if recent:
        lines = [f"{turn['role'].capitalize()}: {turn['content']}" for turn in recent]
        parts.append("Recent turns:\n" + "\n".join(lines))
    return "\n".join(parts)


def _cancelled(text: str) -> bool:
    return text.strip().casefold() in {"cancel", "never mind", "nevermind"}


def _confirms_salary_metric(text: str) -> bool:
    normalized = text.strip().casefold().strip("?.! ")
    if normalized in {
        "yes", "yes please", "yeah", "yep", "yup", "sure", "ok", "okay",
        "go ahead", "correct", "that's right", "thats right",
        "salary", "salaries", "pay", "compensation", "comp", "wage", "wages",
        "earnings", "income", "highest salary", "highest-paid", "highest paid",
        "by salary", "by pay", "salary ranking", "highest-salary ranking",
        "lowest salary", "lowest paid", "lowest-paid",
    }:
        return True
    return bool(
        re.search(
            r"\b(?:highest|lowest|top|bottom|rank|ranking|based|by)\b.*\b(?:salary|salaries|paid|pay|compensation|earnings?|wages?)\b",
            normalized,
        )
    )


def _ensure_conversation_state(state: Dict[str, Any]) -> None:
    """Fill fields added by newer app versions for existing browser sessions."""
    state.setdefault("goal", None)
    if not isinstance(state.get("pending"), dict):
        state["pending"] = None
    state.setdefault("schema_signature", None)
    state.setdefault("last_sql", None)
    state.setdefault("last_result_summary", None)
    if not isinstance(state.get("history"), list):
        state["history"] = []

    if not isinstance(state.get("confirmed_choices"), dict):
        state["confirmed_choices"] = {}
    if not isinstance(state.get("defaults"), dict):
        state["defaults"] = {}
    limit = state["defaults"].get("result_limit", 10)
    if isinstance(limit, bool) or not isinstance(limit, int):
        limit = 10
    state["defaults"]["result_limit"] = max(1, min(limit, 50))


def _remember_ready(state: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    plan = decision.get("plan", {})
    operation = plan.get("operation")
    assumptions = {}

    if operation in _LIMITED_OPERATIONS and plan.get("limit") is None:
        plan["limit"] = state["defaults"]["result_limit"]
        assumptions["result_limit"] = plan["limit"]
        preview = build_query_preview(plan)
        decision["sql"] = preview["sql"]
        decision["parameters"] = preview["parameters"]

    if plan.get("department"):
        state["confirmed_choices"]["department"] = plan["department"]
    if operation == "top_employees_by_salary":
        state["confirmed_choices"]["ranking_metric"] = "salary"

    state["goal"] = decision.get("summary")
    state["last_sql"] = decision.get("sql")
    decision["confirmed_choices"] = dict(state["confirmed_choices"])
    decision["assumptions"] = assumptions
    return decision


def process_user_message(
    state: Dict[str, Any],
    message: str,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Resolve a pending follow-up first, otherwise plan a new request."""
    _ensure_conversation_state(state)
    text = " ".join(message.split())
    pending = state.get("pending")
    context = format_conversation_context(state)
    append_turn(state, "user", text)

    if pending:
        if _cancelled(text):
            state["pending"] = None
            reply = "Okay, I cancelled that request."
            append_turn(state, "assistant", reply)
            return {"status": "message", "message": reply}

        kind = pending.get("kind")
        if kind == "recovery_retry":
            answer = text.casefold().strip("?.! ")
            if answer in {"cancel", "no", "no thanks", "never mind", "nevermind"}:
                state["pending"] = None
                reply = "Okay, I cancelled that request."
                append_turn(state, "assistant", reply)
                return {"status": "message", "message": reply}
            retry_question = (
                pending.get("original_question", "")
                if answer in {"yes", "yes please", "retry", "try again", "continue"}
                else text
            )
            # Keep the original question pending until planning returns. If it
            # raises an exception, the UI can offer a retry without losing intent.
            decision = plan_question(
                retry_question,
                use_llm=use_llm,
                conversation_context=context,
            )
            if decision.get("status") == "ready":
                state["pending"] = None
                return _remember_ready(state, decision)
            if decision.get("status") == "needs_clarification":
                state["pending"] = decision.get("pending")
                append_turn(state, "assistant", decision.get("message", ""))
                return decision
            state["pending"] = None
            reply = (
                "I couldn't map that to a supported question. Rephrase it or choose "
                "one of the examples."
            )
            append_turn(state, "assistant", reply)
            return {
                "status": "unsupported",
                "message": reply,
            }

        if kind == "top_metric":
            if _confirms_salary_metric(text):
                original_question = pending.get("original_question", "show employees")
                decision = plan_question(
                    f"{original_question} by salary",
                    use_llm=use_llm,
                    conversation_context=context,
                )
                if decision.get("status") == "ready":
                    decision = _remember_ready(state, decision)
                    state["pending"] = None
                    return decision
                state["pending"] = decision.get("pending")
                append_turn(state, "assistant", decision.get("message", ""))
                return decision
            reply = (
                "The sample only supports ranking by salary. Reply 'highest salary' "
                "to continue, or 'cancel' to stop."
            )
            append_turn(state, "assistant", reply)
            return {
                "status": "needs_clarification",
                "message": reply,
                "pending": pending,
            }

        if kind in {"average_department", "list_department", "count_department"}:
            department = resolve_department(text.strip("?.! "))
            if department is None:
                choices = ", ".join(get_available_departments())
                reply = f"I couldn't match that department. Choose one of: {choices}."
                append_turn(state, "assistant", reply)
                return {
                    "status": "needs_clarification",
                    "message": reply,
                    "pending": pending,
                }
            state["pending"] = None
            state["confirmed_choices"]["department"] = department
            operation_question = {
                "average_department": f"average salary in {department}",
                "list_department": f"list employees in {department}",
                "count_department": f"how many employees are in {department}",
            }[kind]
            decision = plan_question(operation_question, conversation_context=context)
            if decision.get("status") == "ready":
                return _remember_ready(state, decision)
            return decision

        if kind == "generic":
            original_question = pending.get("original_question", "").strip()
            combined = f"{original_question}. User clarification: {text}" if original_question else text
            state["pending"] = None
            decision = plan_question(
                combined,
                use_llm=use_llm,
                conversation_context=context,
            )
            if decision.get("status") == "ready":
                return _remember_ready(state, decision)
            if decision.get("status") == "needs_clarification":
                state["pending"] = decision.get("pending")
                append_turn(state, "assistant", decision.get("message", ""))
            return decision

        state["pending"] = None

    state["confirmed_choices"] = {}
    decision = plan_question(text, use_llm=use_llm, conversation_context=context)
    if decision.get("status") == "needs_clarification":
        state["pending"] = decision.get("pending")
        append_turn(state, "assistant", decision.get("message", ""))
    elif decision.get("status") == "ready":
        state["pending"] = None
        return _remember_ready(state, decision)
    else:
        state["pending"] = None
        if decision.get("message"):
            append_turn(state, "assistant", decision["message"])
    return decision


def record_result(state: Dict[str, Any], explanation: str) -> None:
    state["last_result_summary"] = explanation
