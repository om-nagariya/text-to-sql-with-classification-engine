"""Ask questions against the currently connected database."""

import logging
import difflib
import re
import uuid

import streamlit as st

from conversation import new_conversation_state, process_user_message, record_result
from database import execute_plan
from llm_interpreter import interpret_database_plan
from result_formatter import explain_result
from user_database import UnsafeQueryError, build_safe_query_plan, execute_read_only_query

logger = logging.getLogger(__name__)


def _safe_provider_details(error: Exception) -> str | None:
    """Keep only short API labels; never surface a provider's raw response body."""
    details = []
    for attribute, label in (("type", "type"), ("code", "code"), ("param", "field")):
        value = getattr(error, attribute, None)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\-/]{1,80}", value):
            details.append(f"{label}={value}")
    return "; ".join(details) if details else None


def _planning_failure_message(error: Exception, *, custom_database: bool) -> str:
    """Explain provider failures without exposing request contents or credentials."""
    error_name = type(error).__name__
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        status = None

    if isinstance(error, RuntimeError) and str(error) in {
        "GROQ_API_KEY is not configured.",
        "OPENROUTER_API_KEY is not configured.",
    }:
        explanation = "The selected provider's API key is missing. Set OPENROUTER_API_KEY or GROQ_API_KEY in the app environment and restart it."
    elif isinstance(error, RuntimeError) and "TEXT2SQL_PROVIDER must be" in str(error):
        explanation = "The provider setting is invalid. Set TEXT2SQL_PROVIDER to auto, openrouter, or groq."
    elif status == 401 or error_name == "AuthenticationError":
        explanation = "The selected provider rejected its API key. Check the key for the provider shown in the sidebar, then restart the app."
    elif status == 403 or error_name in {"PermissionDeniedError", "ForbiddenError"}:
        explanation = "The provider denied access to this model or account. Check model access and account limits with that provider."
    elif status == 404 or error_name == "NotFoundError":
        explanation = "The configured model or API endpoint was not found. Check TEXT2SQL_MODEL and TEXT2SQL_BASE_URL."
    elif status == 413:
        explanation = "The selected schema is too large for one model request. On Database setup, select fewer relevant tables and try again."
    elif status == 402:
        explanation = "The provider says the request needs more available credits or exceeded its spending limit. Check the account's balance and limits."
    elif status == 429 or error_name == "RateLimitError":
        explanation = "The provider rate-limited the request or the account reached its usage limit. Wait briefly, check its limits, then retry."
    elif status in {400, 422}:
        provider_details = _safe_provider_details(error)
        diagnostic = f" Provider detail: {provider_details}." if provider_details else f" Safe diagnostic: HTTP {status}."
        explanation = (
            "The model provider rejected the request. Check that the configured model supports JSON responses and that the API endpoint is correct; "
            "if the provider identifies a request field, the safe field name is shown here."
            f"{diagnostic}"
        )
    elif status is not None and status >= 500:
        explanation = "The model provider is temporarily unavailable. Wait briefly and retry."
    elif error_name in {"APIConnectionError", "APITimeoutError", "Timeout"}:
        explanation = "The app couldn't reach the model provider before the request timed out. Check the internet connection and retry."
    elif error_name == "ValidationError":
        explanation = "The model response didn't match the app's required plan format. Retry once; if it repeats, check the configured model."
    elif isinstance(error, RuntimeError) and "did not return a structured" in str(error):
        explanation = "The model returned an empty plan. Retry the question or check the configured model."
    else:
        diagnostic = f"Safe diagnostic: {error_name}"
        if status is not None:
            diagnostic += f" (HTTP {status})"
        explanation = f"The model couldn't prepare a query plan. {diagnostic}. Check the model/API settings, then retry."

    privacy = (
        "No database query ran, and no database rows or query results were sent to the model."
        if custom_database
        else "No database query ran."
    )
    return f"{explanation}\n\n{privacy}"


def _normalised_intent_words(question: str) -> list[str]:
    words = re.findall(r"[a-z0-9_]+", question.casefold())
    known_terms = [
        "table", "tables", "schema", "schemas", "column", "columns",
        "example", "examples",
    ]
    corrected = []
    for word in words:
        if word in known_terms:
            corrected.append(word)
            continue
        match = difflib.get_close_matches(word, known_terms, n=1, cutoff=0.78)
        corrected.append(match[0] if match else word)
    return corrected


def _local_custom_answer(question: str, schema: dict) -> dict | None:
    """Answer schema and onboarding questions from inspected metadata, offline."""
    words = _normalised_intent_words(question)
    joined = " ".join(words)
    metadata_actions = r"(?:show|list|display|describe|see|view|give|tell)"
    schema_question = re.match(
        rf"^(?:{metadata_actions})(?: me)? (?:(?:all|available|the|database) )*(?:tables|schema|schemas)\b",
        joined,
    ) or re.match(
        r"^(?:what|which)(?: are| is)? (?:(?:all|available|the|database) )*(?:tables|schema|schemas)\b",
        joined,
    )
    column_question = re.match(
        rf"^(?:{metadata_actions})(?: me)? (?:(?:all|available|the) )*columns?\b|"
        r"^(?:what|which)(?: are| is)? (?:(?:all|available|the) )*columns?\b",
        joined,
    )
    asks_columns = bool(re.search(r"\bcolumns?\b", joined))
    is_schema_question = bool(
        schema_question
        or column_question
        or joined in {"tables", "schema", "schemas", "columns", "column"}
    )
    is_help_question = (
        bool(set(words) & {"help", "example", "examples"})
        or "what can i enter" in joined
        or "what can i ask" in joined
        or "what should i ask" in joined
        or "how can i ask" in joined
        or "how do i ask" in joined
    )

    tables = schema.get("tables", []) if isinstance(schema, dict) else []
    if is_schema_question:
        lowered_question = question.casefold()
        named_tables = [
            table for table in tables
            if re.search(
                rf"(?<![a-z0-9_]){re.escape(str(table.get('table', '')).casefold())}(?![a-z0-9_])",
                lowered_question,
            )
        ]
        visible_tables = named_tables if asks_columns and named_tables else tables
        rows = []
        for table in visible_tables:
            column_descriptions = []
            for column in table.get("columns", []):
                name = str(column.get("name", ""))
                type_name = str(column.get("type", ""))
                description = f"{name} ({type_name})" if type_name else name
                if column.get("primary_key"):
                    description += ", primary key"
                column_descriptions.append(description)
            rows.append(
                {
                    "Table or view": str(table.get("qualified_name", table.get("table", ""))),
                    "Type": str(table.get("kind", "table")),
                    "Columns": "; ".join(column_descriptions),
                }
            )
        return {"kind": "table_info", "tables": rows}

    if is_help_question:
        examples = []
        for table in tables[:3]:
            table_name = str(table.get("qualified_name", table.get("table", "")))
            if not table_name:
                continue
            examples.extend(
                [f"List up to 10 rows from {table_name}", f"Count records in {table_name}"]
            )
            numeric_columns = [
                str(column.get("name", ""))
                for column in table.get("columns", [])
                if any(
                    token in str(column.get("type", "")).casefold()
                    for token in ("int", "numeric", "decimal", "float", "double", "real")
                )
            ]
            if numeric_columns:
                meaningful = ("mark", "score", "salary", "amount", "price", "grade", "point", "total", "value", "cost")
                preferred = [
                    name for name in numeric_columns
                    if any(token in name.casefold() for token in meaningful)
                ]
                fallback = [
                    name for name in numeric_columns
                    if not any(token in name.casefold() for token in ("id", "roll", "number", "_no", "no_"))
                ]
                metric = (preferred or fallback or numeric_columns)[0]
                examples.append(
                    f"Calculate the average {metric} in {table_name}"
                )
        return {
            "kind": "question_help",
            "examples": examples,
            "model_enabled": st.session_state.get("allow_cloud_model", False),
        }
    return None


def _local_named_table_plan(question: str, database) -> dict | None:
    """Build a bounded row-list plan for an explicit, unambiguous table request."""
    words = _normalised_intent_words(question)
    word_set = set(words)
    if not word_set & {"show", "list", "display", "get", "give", "see", "fetch"}:
        return None
    if word_set & {
        "top", "highest", "lowest", "most", "least", "best", "worst",
        "average", "avg", "mean", "count", "sum", "total", "group", "grouped",
        "where", "between", "over", "under", "above", "below", "older", "younger",
        "by", "order", "sort", "ascending", "descending", "asc", "desc",
    }:
        return None
    if any(word.isdigit() for word in words):
        return None

    lowered_question = question.casefold()
    matched_tables = [
        table for table in database.schema.get("tables", [])
        if re.search(
            rf"(?<![a-z0-9_]){re.escape(str(table.get('table', '')).casefold())}(?![a-z0-9_])",
            lowered_question,
        )
    ]
    if len(matched_tables) != 1:
        return None

    table = matched_tables[0]
    table_name = table.get("qualified_name", table.get("table"))
    table_words = set(_normalised_intent_words(str(table.get("table", ""))))
    column_words = word_set - table_words - {
        "show", "list", "display", "get", "give", "see", "fetch", "the", "a", "an",
        "from", "in", "of", "all", "me", "please", "first", "rows", "row", "records",
        "record", "student", "students", "employee", "employees",
    }
    if "names" in column_words:
        column_words.add("name")
    if "ages" in column_words:
        column_words.add("age")
    if "subjects" in column_words:
        column_words.add("subject")

    selected_columns = []
    for column in table.get("columns", []):
        parts = set(re.findall(r"[a-z0-9]+", str(column.get("name", "")).casefold()))
        if parts & column_words:
            selected_columns.append({"table": table_name, "column": column.get("name")})

    draft = {
        "intent": "select",
        "tables": [table_name],
        "columns": selected_columns,
        "joins": [],
        "filters": [],
        "aggregate": None,
        "aggregate_table": None,
        "aggregate_column": None,
        "group_by": [],
        "order_by": [],
        "limit": None,
        "distinct": False,
        "needs_clarification": False,
        "clarification": None,
        "summary": "Rows from the table you named",
    }
    try:
        return build_safe_query_plan(
            database,
            draft,
            requested_limit=st.session_state.get("default_row_limit", 10),
        )
    except UnsafeQueryError:
        return None


def _add_text(text: str) -> None:
    st.session_state.messages.append({"role": "assistant", "kind": "text", "text": text})


def _add_retry(message: str, question: str, database_id: str, mode: str) -> None:
    st.session_state.messages.append(
        {
            "role": "assistant", "kind": "retry", "id": uuid.uuid4().hex,
            "text": message, "question": question,
            "database_id": database_id, "mode": mode,
        }
    )


def _decision_to_messages(decision: dict, *, mode: str, database_id: str) -> None:
    if decision.get("status") == "ready":
        st.session_state.messages.append(
            {
                "role": "assistant", "kind": "plan", "mode": mode,
                "database_id": database_id, "id": uuid.uuid4().hex,
                "decision": decision, "plan": decision["plan"],
                "sql": decision.get("sql"), "result": None, "explanation": None,
                "statement": decision.get("statement"),
            }
        )
        return
    message = decision.get("message", "I couldn't prepare that question. Try rephrasing it.")
    if decision.get("notice"):
        message += "\n\n" + decision["notice"]
    _add_text(message)


def _followup_as_question(pending: dict | None, prompt: str) -> str:
    """Restore the full request when an error happened during a clarification."""
    if not isinstance(pending, dict):
        return prompt
    original = pending.get("original_question", "").strip()
    answer = prompt.strip().casefold().strip("?.! '")
    if pending.get("kind") == "top_metric" and (
        answer in {
            "yes", "yes please", "yeah", "yep", "sure", "correct",
            "salary", "highest salary", "highest paid", "highest-paid",
            "by salary", "salary ranking",
        }
        or ("salary" in answer or "salar" in answer or "paid" in answer)
    ):
        return f"{original} by salary"
    if pending.get("kind") == "recovery_retry" and answer in {
        "yes", "yes please", "retry", "try again", "continue",
    }:
        return original
    department_actions = {
        "average_department": "average salary in",
        "list_department": "list employees in",
        "count_department": "how many employees are in",
    }
    action = department_actions.get(pending.get("kind"))
    return f"{action} {prompt}" if action else prompt


def _plan_custom_question(question: str) -> dict:
    """Get a structured schema-only plan, then build SQL locally."""
    database = st.session_state.active_database
    draft = interpret_database_plan(
        question, database.schema_context, database.dialect
    )
    try:
        return build_safe_query_plan(
            database,
            draft,
            requested_limit=st.session_state.get("default_row_limit", 10),
        )
    except UnsafeQueryError as error:
        return {
            "status": "unsupported",
            "message": f"I couldn't safely prepare that query. {error} No query was sent to the database.",
        }


def _retry_custom_question(message: dict) -> None:
    if message["database_id"] != st.session_state.database_id:
        _add_text("The active database changed. Please ask your question again.")
        return
    try:
        decision = _plan_custom_question(message["question"])
    except Exception as error:
        status = getattr(error, "status_code", None)
        logger.error("Custom query planning failed (type=%s, status=%s).", type(error).__name__, status)
        message["text"] = _planning_failure_message(error, custom_database=True)
        return
    st.session_state.custom_pending = (
        {"question": message["question"]}
        if decision.get("status") == "needs_clarification"
        else None
    )
    _decision_to_messages(decision, mode="custom", database_id=st.session_state.database_id)


def _retry_sample_question(message: dict) -> None:
    if message["database_id"] != st.session_state.database_id:
        _add_text("The active database changed. Please ask your question again.")
        return
    conversation = st.session_state.conversation
    conversation["pending"] = None
    try:
        decision = process_user_message(
            conversation, message["question"],
            use_llm=st.session_state.get("allow_cloud_model", False),
        )
    except Exception as error:
        status = getattr(error, "status_code", None)
        logger.error("Sample query planning failed (type=%s, status=%s).", type(error).__name__, status)
        message["text"] = _planning_failure_message(error, custom_database=False)
        conversation["pending"] = {
            "kind": "recovery_retry", "original_question": message["question"],
        }
        return
    _decision_to_messages(decision, mode="sample", database_id=st.session_state.database_id)


def _render_plan(message: dict) -> None:
    decision = message["decision"]
    st.markdown(f"**Plan:** {decision['summary']}")
    if decision.get("confirmed_choices"):
        st.write("Understood:", decision["confirmed_choices"])
    if decision.get("assumptions"):
        count = decision["assumptions"].get("result_limit")
        if count:
            st.caption(f"Showing up to {count} rows unless you ask for fewer.")
    if message["mode"] == "custom":
        st.caption("The model received your question and selected schema metadata only. It returned a structured plan; this app built the SQL locally. Database rows and query results stay out of model requests.")
        st.caption(f"Maximum rows for this plan: {decision['plan'].get('limit', st.session_state.get('default_row_limit', 10))}.")

    with st.expander("Show SQL preview", expanded=False):
        st.code(message["sql"], language="sql")
        if decision.get("parameters"):
            st.write("Bound values:", decision["parameters"])
        st.caption("Review this query before running it. Filter values are bound separately. The app uses read-only safeguards and displays at most 50 rows.")

    if message.get("result") is None:
        if message["database_id"] != st.session_state.database_id:
            st.warning("The active database changed. Ask this question again to run it.")
            return
        if st.button("Run read-only query", key=f"run_query_{message['id']}", type="primary"):
            if message["mode"] == "sample":
                result = execute_plan(message["plan"])
                explanation = explain_result(message["plan"], result)
            else:
                result = execute_read_only_query(
                    st.session_state.active_database,
                    message["statement"],
                    row_limit=message["plan"].get("limit", 10),
                )
                if result.get("status") == "error":
                    explanation = result.get("safe_error", "The query could not run safely.")
                elif result.get("status") == "empty":
                    explanation = "The query ran, but no rows matched."
                else:
                    explanation = f"Returned {result['row_count']} rows."
                    if result.get("truncated"):
                        explanation += f" Showing the first {result['limit']} rows."
            message["result"] = result
            message["explanation"] = explanation
            if message["mode"] == "sample":
                record_result(st.session_state.conversation, explanation)
            st.rerun()
        return

    result = message["result"]
    if result.get("status") == "error":
        st.error(message["explanation"])
    else:
        st.success(message["explanation"])
        if result.get("rows"):
            st.dataframe(result["rows"], hide_index=True, width="stretch")


st.title("Ask your data")
database = st.session_state.get("active_database")
if database is None:
    st.info("Connect to a database on the Database setup page to get started.")
    st.stop()

st.caption(f"Connected to **{database.label}** ({database.database_type}).")
if database.database_type == "Sample SQLite":
    st.caption("Ask about salaries, employees, departments, or highest-salary ranking.")
elif not st.session_state.get("allow_cloud_model", False):
    st.info("You can list tables or ask for examples here without model access. For natural-language questions about the data, turn on ‘Allow model interpretation’ in the sidebar; the provider receives your question and selected schema metadata only.")
else:
    st.caption(
        "Try a list, count, average, grouped summary, filter, or ranking question. "
        "Use the table and column names shown on Database setup when a name is unclear."
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "kind": "text", "text": "Ask a question about the connected database. I’ll show you the read-only query before it runs."}
    ]
if "conversation" not in st.session_state:
    st.session_state.conversation = new_conversation_state()

for message in list(st.session_state.messages):
    with st.chat_message(message["role"]):
        kind = message.get("kind", "text")
        if kind == "plan":
            _render_plan(message)
        elif kind == "retry":
            st.write(message["text"])
            label = "Retry planning" if message["mode"] == "custom" else "Retry preview"
            if st.button(label, key=f"retry_{message['id']}"):
                if message["mode"] == "custom":
                    _retry_custom_question(message)
                else:
                    _retry_sample_question(message)
                st.rerun()
        elif kind == "table_info":
            st.write("These names and columns come from the connected schema. No table rows were read.")
            if message["tables"]:
                st.dataframe(message["tables"], hide_index=True, width="stretch")
            else:
                st.info("No tables or views are selected. Choose tables on Database setup.")
        elif kind == "question_help":
            st.write("Try one of these questions, using names from your database:")
            if message["examples"]:
                for example in message["examples"]:
                    st.code(example, language=None)
            else:
                st.info("No tables are selected yet. Choose tables on Database setup first.")
            if not message["model_enabled"]:
                st.caption("Turn on ‘Allow model interpretation’ in the sidebar to ask these data questions. Table and schema listings work without it.")
        else:
            st.write(message["text"])

prompt = st.chat_input("Ask a question about this database")
if prompt:
    st.session_state.messages.append({"role": "user", "kind": "text", "text": prompt})
    database = st.session_state.active_database
    if database.database_type == "Sample SQLite":
        pending_before = st.session_state.conversation.get("pending")
        retry_question = _followup_as_question(pending_before, prompt)
        try:
            decision = process_user_message(
                st.session_state.conversation, prompt,
                use_llm=st.session_state.get("allow_cloud_model", False),
            )
        except Exception as error:
            logger.error("Sample query planning failed (%s).", type(error).__name__)
            st.session_state.conversation["pending"] = {
                "kind": "recovery_retry", "original_question": retry_question,
            }
            _add_retry(
                "Your question may still be valid, but a temporary planning issue "
                "interrupted the preview. Is this what you meant? Reply ‘yes’ to "
                "retry or rephrase it. No database query ran.",
                retry_question,
                st.session_state.database_id,
                "sample",
            )
        else:
            _decision_to_messages(decision, mode="sample", database_id=st.session_state.database_id)
    else:
        pending = st.session_state.get("custom_pending")
        normalized = prompt.strip().casefold().strip("?.! '")
        if pending and normalized in {"cancel", "never mind", "nevermind"}:
            st.session_state.custom_pending = None
            _add_text("Okay, I cancelled that request.")
        elif local_answer := _local_custom_answer(prompt, database.schema):
            st.session_state.messages.append({"role": "assistant", **local_answer})
        elif not pending and (local_decision := _local_named_table_plan(prompt, database)):
            st.session_state.custom_pending = None
            _decision_to_messages(local_decision, mode="custom", database_id=st.session_state.database_id)
        elif not st.session_state.get("allow_cloud_model", False):
            _add_text("Model interpretation is turned off. Turn on ‘Allow model interpretation’ in the sidebar to let the configured provider prepare data questions. It receives only your question and selected schema; database rows and query results stay in this app.")
        else:
            question = f"Original question: {pending['question']}\nUser clarification: {prompt}" if pending else prompt
            try:
                decision = _plan_custom_question(question)
            except Exception as error:
                status = getattr(error, "status_code", None)
                logger.error("Custom query planning failed (type=%s, status=%s).", type(error).__name__, status)
                st.session_state.custom_pending = {"question": question}
                _add_retry(
                    _planning_failure_message(error, custom_database=True),
                    question,
                    st.session_state.database_id,
                    "custom",
                )
            else:
                st.session_state.custom_pending = {"question": question} if decision.get("status") == "needs_clarification" else None
                _decision_to_messages(decision, mode="custom", database_id=st.session_state.database_id)
    st.rerun()
