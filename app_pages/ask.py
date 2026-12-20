"""Ask questions against the currently connected database."""

import logging
import difflib
import re
import uuid

import streamlit as st

from conversation import (
    append_turn,
    format_conversation_context,
    new_conversation_state,
    process_user_message,
    record_result,
)
from database import execute_plan
from llm_interpreter import (
    LLMInterpreterError,
    classify_and_generate_sql,
    correct_sql_query,
)
from planner import validate_read_only_sql
from result_formatter import explain_result
from user_database import (
    UnsafeQueryError,
    build_safe_query_plan,
    execute_read_only_query,
    execute_read_only_sql,
)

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
    """Explain Gemini failures cleanly without exposing request contents or credentials."""
    if isinstance(error, LLMInterpreterError):
        explanation = error.user_message
    else:
        error_name = type(error).__name__
        status = getattr(error, "status_code", None) or getattr(error, "code", None)
        if not isinstance(status, int):
            status = None

        if status == 401:
            explanation = "Google Gemini rejected your GEMINI_API_KEY. Check the key in .env and restart the app."
        elif status == 403:
            explanation = "Google Gemini denied access to this model or account. Check permissions and limits in Google AI Studio."
        elif status == 404:
            explanation = "The configured Gemini model was not found. Check GEMINI_MODEL in .env."
        elif status == 413:
            explanation = "The selected schema is too large for one Gemini request. On Database setup, select fewer relevant tables and try again."
        elif status == 429:
            explanation = "The Gemini API rate limit or quota was reached. Wait briefly, check your usage limits, and retry."
        elif status is not None and status >= 500:
            explanation = "Google Gemini is temporarily unavailable. Wait briefly and retry."
        elif error_name == "ValidationError":
            explanation = "Gemini returned JSON that didn't match the required schema. Please retry your question."
        else:
            diagnostic = f"Safe diagnostic: {error_name}"
            if status is not None:
                diagnostic += f" (HTTP {status})"
            explanation = f"Gemini couldn't prepare a response. {diagnostic}. Check your GEMINI_API_KEY and GEMINI_MODEL settings, then retry."

    privacy = (
        "No database query ran, and no database rows or query results were sent to Gemini."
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
                "original_question": decision.get("original_question", ""),
                "self_corrected": False,
                "corrected_note": None,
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


def _decision_from_gemini_response(
    response: dict,
    *,
    question: str,
    dialect: str,
    row_limit: int,
) -> dict:
    """Convert a structured ClassificationSQLResponse into an app decision."""
    intent = response.get("intent")
    explanation = (response.get("explanation") or "").strip()
    clarification = (response.get("clarification_question") or "").strip()
    sql_query = (response.get("sql_query") or "").strip()

    if response.get("needs_clarification") or intent == "clarification_needed":
        prompt_text = clarification or explanation or "Could you clarify which table, column, or filter you mean?"
        if explanation and clarification and explanation.casefold() != clarification.casefold():
            prompt_text = f"{explanation}\n\n{clarification}"
        return {
            "status": "needs_clarification",
            "message": prompt_text,
            "pending": {
                "kind": "generic",
                "original_question": question,
                "clarification_question": clarification or prompt_text,
            },
        }

    if intent == "general_chat":
        return {
            "status": "message",
            "message": explanation or "Ask a question about the connected database tables and columns.",
        }

    if intent == "out_of_scope" or intent != "sql_query":
        return {
            "status": "unsupported",
            "message": explanation or "That request is outside the scope of the connected database schema.",
        }

    is_safe, safety_reason = validate_read_only_sql(sql_query, dialect=dialect)
    if not is_safe:
        return {
            "status": "unsupported",
            "message": f"Blocked generated query for safety. {safety_reason}",
        }

    summary = explanation or "Read-only SQL query generated for your question."
    return {
        "status": "ready",
        "summary": summary,
        "plan": {
            "operation": "generated_sql",
            "limit": max(1, min(int(row_limit), 50)),
            "explanation": summary,
        },
        "statement": None,
        "sql": sql_query,
        "parameters": None,
        "original_question": question,
    }


def _plan_custom_question(question: str, *, conversation_context: str = "") -> dict:
    """Classify the request and generate validated read-only SQL via Gemini."""
    database = st.session_state.active_database
    response = classify_and_generate_sql(
        question,
        database.schema_context,
        dialect=database.dialect,
        conversation_context=conversation_context,
    )
    return _decision_from_gemini_response(
        response,
        question=question,
        dialect=database.dialect,
        row_limit=st.session_state.get("default_row_limit", 10),
    )


def _retry_custom_question(message: dict) -> None:
    if message["database_id"] != st.session_state.database_id:
        _add_text("The active database changed. Please ask your question again.")
        return
    context = format_conversation_context(st.session_state.conversation)
    try:
        decision = _plan_custom_question(message["question"], conversation_context=context)
    except Exception as error:
        status = getattr(error, "status_code", None)
        logger.error("Custom query planning failed (type=%s, status=%s).", type(error).__name__, status)
        message["text"] = _planning_failure_message(error, custom_database=True)
        return
    if decision.get("status") == "needs_clarification":
        st.session_state.custom_pending = {"question": message["question"]}
        st.session_state.conversation["pending"] = decision.get("pending")
    else:
        st.session_state.custom_pending = None
        st.session_state.conversation["pending"] = None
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


def _execute_custom_message_with_retry(message: dict) -> tuple[dict, str]:
    """Run a custom/generated read-only query; self-correct once on SQL errors."""
    database = st.session_state.active_database
    row_limit = message["plan"].get("limit", 10)
    if message["plan"].get("operation") == "generated_sql":
        result = execute_read_only_sql(database, message["sql"], row_limit=row_limit)
        if (
            result.get("status") == "error"
            and not result.get("blocked")
            and not message.get("self_corrected")
            and st.session_state.get("allow_cloud_model", False)
            and result.get("raw_error")
        ):
            message["self_corrected"] = True
            try:
                fixed = correct_sql_query(
                    question=message.get("original_question") or message["decision"].get("summary", ""),
                    failed_sql=message["sql"],
                    error_message=result["raw_error"],
                    schema_context=database.schema_context,
                    dialect=database.dialect,
                )
            except Exception as error:
                logger.warning("SQL self-correction skipped (%s).", type(error).__name__)
            else:
                fixed_sql = (fixed.get("sql_query") or "").strip()
                if fixed.get("intent") == "sql_query" and fixed_sql:
                    is_safe, _ = validate_read_only_sql(fixed_sql, dialect=database.dialect)
                    if is_safe:
                        message["sql"] = fixed_sql
                        if fixed.get("explanation"):
                            message["plan"]["explanation"] = fixed["explanation"].strip()
                            message["decision"]["summary"] = fixed["explanation"].strip()
                        message["corrected_note"] = (
                            "The initial query hit a database error, so Gemini automatically "
                            "corrected the SQL and retried once."
                        )
                        result = execute_read_only_sql(database, fixed_sql, row_limit=row_limit)
    else:
        result = execute_read_only_query(database, message["statement"], row_limit=row_limit)

    explanation = explain_result(message["plan"], result)
    return result, explanation


def _render_plan(message: dict) -> None:
    decision = message["decision"]
    st.markdown(f"**Explanation:** {decision['summary']}")
    if decision.get("confirmed_choices"):
        st.write("Understood:", decision["confirmed_choices"])
    if decision.get("assumptions"):
        count = decision["assumptions"].get("result_limit")
        if count:
            st.caption(f"Showing up to {count} rows unless you ask for fewer.")
    if message.get("corrected_note"):
        st.info(message["corrected_note"])
    if message["mode"] == "custom":
        st.caption(
            "Gemini received your question and selected schema metadata only. "
            "Database rows and query results stay in this app."
        )
        st.caption(f"Maximum rows for this query: {decision['plan'].get('limit', st.session_state.get('default_row_limit', 10))}.")

    with st.expander("Generated SQL query", expanded=True):
        st.code(message["sql"], language="sql")
        if decision.get("parameters"):
            st.write("Bound values:", decision["parameters"])
        st.caption("Read-only safety checks are enforced before execution (at most 50 rows displayed).")

    if message.get("result") is None:
        if message["database_id"] != st.session_state.database_id:
            st.warning("The active database changed. Ask this question again to run it.")
            return
        if st.button("Run read-only query", key=f"run_query_{message['id']}", type="primary"):
            if message["mode"] == "sample":
                result = execute_plan(message["plan"])
                explanation = explain_result(message["plan"], result)
            else:
                result, explanation = _execute_custom_message_with_retry(message)
            message["result"] = result
            message["explanation"] = explanation
            record_result(st.session_state.conversation, explanation)
            st.rerun()
        return

    result = message["result"]
    if result.get("status") == "error":
        st.error(message["explanation"])
        if result.get("raw_error") and not result.get("blocked"):
            st.caption(f"Database message: {result['raw_error']}")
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
        if local_answer := _local_custom_answer(prompt, database.schema):
            st.session_state.messages.append({"role": "assistant", **local_answer})
            st.rerun()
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
            st.session_state.conversation["pending"] = None
            append_turn(st.session_state.conversation, "user", prompt)
            append_turn(st.session_state.conversation, "assistant", "Okay, I cancelled that request.")
            _add_text("Okay, I cancelled that request.")
        elif local_answer := _local_custom_answer(prompt, database.schema):
            st.session_state.messages.append({"role": "assistant", **local_answer})
        elif not pending and (local_decision := _local_named_table_plan(prompt, database)):
            st.session_state.custom_pending = None
            st.session_state.conversation["pending"] = None
            _decision_to_messages(local_decision, mode="custom", database_id=st.session_state.database_id)
        elif not st.session_state.get("allow_cloud_model", False):
            _add_text("Model interpretation is turned off. Turn on ‘Allow model interpretation’ in the sidebar to let Google Gemini prepare data questions. It receives only your question and selected schema; database rows and query results stay in this app.")
        else:
            context = format_conversation_context(st.session_state.conversation)
            question = f"Original question: {pending['question']}\nUser clarification: {prompt}" if pending else prompt
            append_turn(st.session_state.conversation, "user", prompt)
            try:
                decision = _plan_custom_question(question, conversation_context=context)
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
                if decision.get("status") == "needs_clarification":
                    st.session_state.custom_pending = {"question": question}
                    st.session_state.conversation["pending"] = decision.get("pending")
                    append_turn(st.session_state.conversation, "assistant", decision.get("message", ""))
                else:
                    st.session_state.custom_pending = None
                    st.session_state.conversation["pending"] = None
                    append_turn(
                        st.session_state.conversation,
                        "assistant",
                        decision.get("summary") or decision.get("message", ""),
                    )
                _decision_to_messages(decision, mode="custom", database_id=st.session_state.database_id)
    st.rerun()
