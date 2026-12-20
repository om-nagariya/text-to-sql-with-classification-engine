"""Deterministic planning first, optional model-assisted interpretation second."""

import difflib
import re
from typing import Any, Dict, Optional, Tuple

try:
    import sqlglot
    from sqlglot import exp as sqlglot_exp
except Exception:  # pragma: no cover
    sqlglot = None  # type: ignore
    sqlglot_exp = None  # type: ignore

from database import (
    build_query_preview,
    find_department_name,
    get_available_departments,
    get_schema_context,
)

_DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b(?:DROP|DELETE|ALTER|TRUNCATE|UPDATE|INSERT|REPLACE|CREATE|ATTACH|"
    r"DETACH|PRAGMA|GRANT|REVOKE|EXEC|EXECUTE|CALL|VACUUM|REINDEX|COPY|LOAD)\b"
    r"|\bINTO\s+(?:OUTFILE|DUMPFILE)\b",
    re.IGNORECASE,
)
_SQL_COMMENT_OR_STRING_RE = re.compile(
    r"(--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")",
)
_DIALECT_MAP = {
    "sqlite": "sqlite",
    "mysql": "mysql",
    "postgresql": "postgres",
    "postgres": "postgres",
}


def _strip_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and quoted literals before keyword checks."""
    return _SQL_COMMENT_OR_STRING_RE.sub(" ", sql)


def validate_read_only_sql(sql: str, dialect: str = "sqlite") -> Tuple[bool, str]:
    """Validate that a SQL string is a single, read-only SELECT statement.

    Blocks destructive or mutating statements (DROP, DELETE, ALTER, TRUNCATE,
    UPDATE, INSERT, CREATE, PRAGMA, etc.) and stacked multi-statement queries.
    """
    if not isinstance(sql, str) or not sql.strip():
        return False, "No SQL query was generated."

    cleaned = sql.strip()
    unquoted = _strip_comments_and_literals(cleaned)

    # Allow at most one trailing semicolon, never stacked statements.
    without_trailing = unquoted.rstrip()
    if without_trailing.endswith(";"):
        without_trailing = without_trailing[:-1]
    if ";" in without_trailing:
        return False, "Multiple SQL statements are not allowed. Only a single SELECT query may run."

    keyword_match = _DESTRUCTIVE_KEYWORDS_RE.search(unquoted)
    if keyword_match:
        return (
            False,
            f"Blocked potentially unsafe SQL keyword: {keyword_match.group(0).upper()}. "
            "Only read-only SELECT queries are allowed.",
        )

    if sqlglot is not None and sqlglot_exp is not None:
        sg_dialect = _DIALECT_MAP.get(dialect.strip().casefold(), "sqlite")
        try:
            statements = [
                stmt for stmt in sqlglot.parse(cleaned, read=sg_dialect) if stmt is not None
            ]
        except Exception as error:
            return False, f"Generated SQL could not be parsed safely: {error}"

        if len(statements) != 1:
            return False, "Only a single read-only SQL statement is allowed."

        root = statements[0]
        allowed_roots = tuple(
            cls
            for name in ("Select", "Union", "Intersect", "Except", "Subquery")
            if (cls := getattr(sqlglot_exp, name, None)) is not None
        )
        if not isinstance(root, allowed_roots):
            return (
                False,
                f"Blocked non-read-only SQL statement ({type(root).__name__}). "
                "Only SELECT queries are allowed.",
            )

        forbidden_types = tuple(
            cls
            for name in (
                "Drop", "Delete", "Alter", "Update", "Insert", "Create",
                "TruncateTable", "Command", "Pragma", "Grant", "Revoke", "Merge",
            )
            if (cls := getattr(sqlglot_exp, name, None)) is not None
        )
        if forbidden_types:
            for node in root.walk():
                if isinstance(node, forbidden_types):
                    return (
                        False,
                        f"Blocked disallowed SQL operation ({type(node).__name__}). "
                        "Only read-only SELECT queries are allowed.",
                    )
    else:
        first_token = unquoted.lstrip().split(None, 1)[0].upper() if unquoted.strip() else ""
        if first_token not in {"SELECT", "WITH"}:
            return False, "Only read-only SELECT queries are allowed."

    return True, "OK"

# Explicit phrasings stay authoritative. The tolerant helpers below handle
# paraphrases that these patterns do not recognise.
_AVERAGE_PATTERN = re.compile(
    r"^(?:what(?:\s+is|'s)\s+)?(?:the\s+)?(?:average|avg)\s+salary"
    r"(?:\s+of\s+employees)?\s+(?:in|for)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_AVERAGE_WORDS = re.compile(r"\b(?:average|avg)\s+salary\b", re.IGNORECASE)
_EMPLOYEE_TERM = r"(?:employees?|empolyees?|employes?|staff|people|ppl|persons?|workers?|members?|earners?|team|everyone|everybody)"
_EMPLOYEE_MENTION = re.compile(rf"\b{_EMPLOYEE_TERM}\b", re.IGNORECASE)
_SINGULAR_EMPLOYEE = re.compile(
    r"\b(?:employee|empolyee|employe|person|worker|earner|member)\b", re.IGNORECASE
)
_TOP_EMPLOYEES = re.compile(rf"\btop\b.*\b{_EMPLOYEE_TERM}\b", re.IGNORECASE)
_HIGH_RANKING_WORD = re.compile(
    r"\b(?:top|highest|best[- ]paid|most|rank|ranking|biggest|largest|max|maximum|richest)\b",
    re.IGNORECASE,
)
_LOW_RANKING_WORD = re.compile(
    r"\b(?:lowest|least|worst|smallest|min|minimum|bottom|poorest)\b",
    re.IGNORECASE,
)
_RANKING_WORD = re.compile(
    r"\b(?:top|highest|best[- ]paid|most|rank|ranking|lowest|least|worst|"
    r"biggest|largest|smallest|maximum|minimum|max|min|bottom|richest|poorest)\b",
    re.IGNORECASE,
)
_SALARY_WORD = re.compile(
    r"\b(?:salary|salaries|sal|paid|salaried|pay|earning|earnings|earn|earns|"
    r"earner|earners|compensation|comp|wage|wages|income|money|richest|poorest)\b",
    re.IGNORECASE,
)
_SALARY_RANKING_PHRASE = re.compile(
    r"\b(?:salary|salaries|sal|highest[- ]salary|lowest[- ]salary|pay)\s+rank(?:ed|ing)?\b",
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

# Tolerant language handling. Department names come from the local database, so
# they are values we resolve here - they are never sent to a model or used as SQL.
_CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "whos": "who is",
    "it's": "it is",
    "there's": "there is",
    "how's": "how is",
}
_TYPOS = {
    "empolyee": "employee",
    "empolyees": "employees",
    "employe": "employee",
    "employes": "employees",
    "salery": "salary",
    "sallary": "salary",
    "salarie": "salary",
    "slary": "salary",
    "salries": "salaries",
    "deparment": "department",
    "departmnt": "department",
    "depatment": "department",
    "dept": "department",
    "depts": "departments",
    "dpt": "department",
    "averge": "average",
    "avrage": "average",
    "avrg": "average",
    "averg": "average",
    "higest": "highest",
    "higst": "highest",
    "lowst": "lowest",
    "peple": "people",
    "ppl": "people",
    "earnr": "earner",
    "moneys": "money",
}
_AMBIGUOUS_SHORT_DEPTS = {"it", "is", "in", "or", "to", "us", "me", "at", "on", "he", "we"}
_DESTRUCTIVE_INTENT_RE = re.compile(
    r"\b(?:drop|delete|remove|erase|wipe|truncate|alter|update|modify|change|"
    r"insert|add row|create table|grant|revoke)\b",
    re.IGNORECASE,
)
_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|yo|sup)[!?. ]*$",
    re.IGNORECASE,
)
_AVERAGE_WORD = re.compile(r"\b(?:average|avg|mean|typical)\b", re.IGNORECASE)
_COUNT_WORD = re.compile(
    r"\b(?:how many|number of|no of|num of|count|headcount|total number|total count|"
    r"size of|total\s+(?:employees?|staff|people|workers?|members?))\b",
    re.IGNORECASE,
)
_BY_DEPARTMENT = re.compile(
    r"\b(?:by department|per department|in each department|for each department|"
    r"for every department|each department|every department|department wise|"
    r"department breakdown|broken down by department)\b",
    re.IGNORECASE,
)
_LIST_WORD = re.compile(
    r"\b(?:list|show|display|give|get|see|fetch|who|which|names?|all|members?|roster)\b",
    re.IGNORECASE,
)
_PERSON_WORD = re.compile(
    r"\b(?:who|someone|anyone|everyone|everybody|people|persons?|members?|staff|team)\b",
    re.IGNORECASE,
)
_EXPLICIT_DEPT_PHRASE_RE = re.compile(
    r"\b(?:in|for|from|of|on)\s+(?:the\s+)?([a-z][a-z0-9 &_-]{1,25}?)(?:\s+(?:department|team|group|staff|employees?|people|workers?))?(?:[?.!,]|$)",
    re.IGNORECASE,
)
_NON_DEPT_STOPWORDS = {
    "the", "this", "that", "each", "every", "all", "my", "our", "your",
    "company", "database", "db", "table", "tables", "sample", "here",
    "salary", "salaries", "pay", "employee", "employees", "staff", "people",
    "workers", "person", "persons", "department", "departments", "average",
    "avg", "mean", "total", "count", "number", "list", "top", "lowest",
    "highest", "most", "least", "order", "group", "me", "them", "us",
}


def _clarification(message: str, kind: str, original_question: str) -> Dict[str, Any]:
    return {
        "status": "needs_clarification",
        "message": message,
        "pending": {"kind": kind, "original_question": original_question},
    }


def _unsupported(message: str) -> Dict[str, Any]:
    return {"status": "unsupported", "message": message}


def _normalise_text(text: str) -> str:
    """Lowercase, expand contractions, fix common typos, and drop punctuation."""
    pre = " ".join(str(text).split())
    # Preserve dotted abbreviations like "i.t." / "I.T." as a single token.
    pre = re.sub(r"\bi\.t\.?(?![a-z0-9])", "it", pre, flags=re.IGNORECASE)
    normalized = pre.casefold()
    for contraction, expanded in _CONTRACTIONS.items():
        normalized = normalized.replace(contraction, expanded)
    words = [_TYPOS.get(word, word) for word in re.findall(r"[a-z0-9]+", normalized)]
    return " ".join(words)


def _is_ambiguous_pronoun_match(raw_question: str, dept_lower: str, normalized: str) -> bool:
    """Avoid treating English pronouns like 'it' as the 'IT' department."""
    if dept_lower not in _AMBIGUOUS_SHORT_DEPTS:
        return False
    # If the user only typed the department name (e.g. a clarification reply), accept it.
    if normalized.strip() == dept_lower:
        return False
    # Accept explicit uppercase form (e.g. "IT", "I.T.") in the original question.
    if re.search(rf"(?<![A-Za-z0-9]){re.escape(dept_lower.upper())}(?![A-Za-z0-9])", raw_question):
        return False
    if re.search(r"\bi\.t\.?(?![a-z0-9])", raw_question, flags=re.IGNORECASE):
        return False
    # Accept lowercase "it" only when paired with clear department context.
    if re.search(
        rf"\b(?:in|for|from|of|on|at)\s+(?:the\s+)?{re.escape(dept_lower)}\b"
        rf"|\b{re.escape(dept_lower)}\s+(?:department|team|staff|employees?|people|workers?|members?|group|avg|average|headcount)\b",
        normalized,
    ):
        return False
    return True


def _extract_explicit_unknown_department(question: str) -> Optional[str]:
    """Detect when a user explicitly named a department that is not in the DB."""
    normalized = _normalise_text(question)
    for match in _EXPLICIT_DEPT_PHRASE_RE.finditer(normalized):
        candidate = match.group(1).strip()
        tokens = candidate.split()
        if not tokens:
            continue
        if len(tokens) > 2:
            continue
        if all(token in _NON_DEPT_STOPWORDS for token in tokens):
            continue
        # Ignore pure numbers and "by department" style fragments.
        if any(token.isdigit() for token in tokens):
            continue
        if tokens[0] in {"each", "every", "which", "what", "who", "salary", "pay", "average"}:
            continue
        return candidate
    return None


def _extract_department(question: str) -> Tuple[Optional[str], str]:
    """Find a real department value in the question and return the rest of it.

    Matching is local and uses only names already stored in the sample database.
    A phrase like "show average sales" becomes department "Sales" plus the
    remaining intent "show average". Near-matches ("salse") are tolerated only
    for unambiguous names of three or more characters. Short names that collide
    with pronouns (e.g. "IT" vs "it") require uppercase or department context.
    """
    raw = str(question)
    normalized = _normalise_text(raw)
    if not normalized:
        return None, normalized
    departments = get_available_departments()
    if not departments:
        return None, normalized
    lowered = [department.casefold() for department in departments]
    words = normalized.split()

    matches = []
    for department in departments:
        dept_lower = department.casefold()
        tokens = dept_lower.split()
        if not tokens:
            continue
        pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(t) for t in tokens) + r"(?![a-z0-9])"
        match = re.search(pattern, normalized)
        if match:
            if _is_ambiguous_pronoun_match(raw, dept_lower, normalized):
                continue
            matches.append(
                (len(tokens), match.start(), department, match.end() - match.start())
            )
    if matches:
        # Prefer the most specific name when one department name contains another.
        _, start, department, length = max(matches, key=lambda item: item[0])
        remainder = normalized[:start] + " " + normalized[start + length :]
        return department, " ".join(remainder.split())

    for word in words:
        if len(word) < 3:
            continue
        # Only fuzzy-match against departments with >= 3 chars to avoid turning "is"/"in" into "IT".
        fuzzy_targets = [name for name in lowered if len(name) >= 3]
        if not fuzzy_targets:
            continue
        close = difflib.get_close_matches(word, fuzzy_targets, n=1, cutoff=0.78)
        if close:
            department = departments[lowered.index(close[0])]
            remainder = " ".join(item for item in words if item != word)
            return department, remainder
    return None, normalized


def resolve_department(candidate: str) -> Optional[str]:
    """Resolve user-written department text to a canonical database value."""
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    direct = find_department_name(candidate.strip())
    if direct is not None:
        return direct
    detected, _ = _extract_department(candidate)
    return detected


def _is_lowest_salary_ranking(question: str) -> bool:
    return bool(
        _LOW_RANKING_WORD.search(question)
        and _SALARY_WORD.search(question)
        and (
            _EMPLOYEE_MENTION.search(question)
            or _SALARY_RANKING_PHRASE.search(question)
            or _PERSON_WORD.search(question)
            or re.search(r"\b(?:smallest|lowest|min|minimum|poorest)\s+(?:salary|salaries|sal|pay)\b", question)
            or re.search(r"\bbottom\s+\d+\s+(?:salaries?|sal|pay|earners?)\b", question)
            or re.search(r"\bpoorest\b", question)
        )
    )


def _is_salary_ranking(question: str) -> bool:
    return bool(
        _RANKING_WORD.search(question)
        and _SALARY_WORD.search(question)
        and (
            _EMPLOYEE_MENTION.search(question)
            or _SALARY_RANKING_PHRASE.search(question)
            or _PERSON_WORD.search(question)
            or re.search(r"\b(?:biggest|largest|highest|max|maximum|richest)\s+(?:salary|salaries|sal|pay)\b", question)
            or re.search(r"\btop\s+\d+\s+(?:salaries?|sal|pay|earners?)\b", question)
            or re.search(r"\b(?:richest|poorest)\b", question)
        )
    )


def _ranking_limit(question: str) -> Optional[int]:
    explicit_limit = re.search(
        r"\b(?:top|bottom|highest|lowest|best|worst)\s+(\d+)\b|\b(\d+)\s+(?=(?:top|bottom|highest|lowest|best[- ]paid|worst[- ]paid)\b)",
        question,
        re.IGNORECASE,
    )
    if explicit_limit:
        return int(explicit_limit.group(1) or explicit_limit.group(2))
    if _SINGULAR_EMPLOYEE.search(question) or re.search(r"\b(?:richest|poorest|biggest|largest|smallest|max|maximum|min|minimum)\b", question):
        return 1
    # "Who earns the most?" asks for one person; "top employees" does not.
    if re.search(r"\bwho\b", question, re.IGNORECASE) and not re.search(r"\b(?:employees?|staff|people|workers?|earners?)\b", question, re.IGNORECASE):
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

    # Format only the chosen operation: other operations may not have a
    # department (for example, the unfiltered highest-salary ranking).
    descriptions = {
        "average_salary_by_department": "Average salary in {department}",
        "top_employees_by_salary": "Employees ranked by highest salary",
        "lowest_employees_by_salary": "Employees ranked by lowest salary",
        "list_employees_by_department": "Employees in {department}",
        "employee_count_in_department": "Employee count in {department}",
        "employee_count_by_department": "Employee count by department",
    }
    return {
        "status": "ready",
        "summary": descriptions[operation].format(**plan),
        "plan": plan,
        "sql": preview["sql"],
        "parameters": preview["parameters"],
    }


def _unknown_department_reply(candidate: str) -> Dict[str, Any]:
    choices = ", ".join(get_available_departments())
    return _unsupported(
        f"I couldn't find a department named '{candidate}' in this database. "
        f"Available departments: {choices}."
    )


def _plan_deterministically(question: str) -> Dict[str, Any]:
    raw = str(question).strip()
    if _GREETING_RE.match(raw):
        return {
            "status": "message",
            "message": (
                "Hi! Ask me about employee salaries, counts, lists, or rankings "
                "(for example: 'average salary in Sales', 'who earns the least', "
                "or 'show tables')."
            ),
        }

    normalized = _normalise_text(raw)
    if not normalized:
        return _unsupported("Enter a question.")

    if _DESTRUCTIVE_INTENT_RE.search(normalized) and not re.search(
        r"\b(?:average|avg|mean|how many|count|list|who)\b", normalized
    ):
        return _unsupported(
            "This assistant is read-only. Requests that modify or delete data "
            "(such as DROP, DELETE, UPDATE, ALTER, TRUNCATE, or INSERT) are blocked."
        )

    department, remainder = _extract_department(raw)

    if _is_lowest_salary_ranking(normalized):
        return _ready(
            "lowest_employees_by_salary",
            limit=_ranking_limit(normalized),
        )

    if _is_salary_ranking(normalized):
        return _ready(
            "top_employees_by_salary",
            limit=_ranking_limit(normalized),
        )

    if re.search(r"\b(?:top|bottom)\b", normalized) and not _SALARY_WORD.search(normalized):
        return _clarification(
            "What should 'top' mean? The current sample supports ranking by salary. "
            "Do you mean highest salary?",
            "top_metric",
            question,
        )

    if _BY_DEPARTMENT.search(normalized) and (
        _COUNT_WORD.search(normalized)
        or _EMPLOYEE_MENTION.search(normalized)
    ):
        return _ready("employee_count_by_department")

    # "average" alone is enough in this sample: salary is its only numeric
    # measure. "show average sales" therefore means "average salary in Sales".
    if _AVERAGE_WORD.search(remainder) or _AVERAGE_WORDS.search(remainder):
        if department is None:
            unknown = _extract_explicit_unknown_department(raw)
            if unknown:
                return _unknown_department_reply(unknown)
            return _clarification(
                "Which department should I use? This prototype averages one department at a time.",
                "average_department",
                question,
            )
        return _ready("average_salary_by_department", department=department)

    if _COUNT_WORD.search(remainder):
        if department is None:
            unknown = _extract_explicit_unknown_department(raw)
            if unknown:
                return _unknown_department_reply(unknown)
            return _clarification(
                "Which department should I count?",
                "count_department",
                question,
            )
        return _ready("employee_count_in_department", department=department)

    if _LIST_WORD.search(remainder) and (
        _EMPLOYEE_MENTION.search(remainder) or _PERSON_WORD.search(remainder)
    ):
        if department is None:
            unknown = _extract_explicit_unknown_department(raw)
            if unknown:
                return _unknown_department_reply(unknown)
            return _clarification(
                "Which department should I list?",
                "list_department",
                question,
            )
        return _ready("list_employees_by_department", department=department)

    # Shorthand like "sales team members" or "IT staff" (department already extracted).
    if department is not None and _EMPLOYEE_MENTION.search(remainder):
        return _ready("list_employees_by_department", department=department)

    return _unsupported(
        "I can help with average salary, employee lists, employee counts, and "
        "highest/lowest-salary ranking. Try 'show average sales', 'who earns the least', "
        "or 'how many employees are in Sales'."
    )


def _model_department(draft: Dict[str, Any], question: str) -> Optional[str]:
    """Fill a missing model department from local department values."""
    candidate = draft.get("department")
    if isinstance(candidate, str) and candidate.strip():
        canonical = find_department_name(candidate.strip())
        if canonical is not None:
            return canonical
    detected, _ = _extract_department(question)
    return detected


def _model_metric(draft: Dict[str, Any], question: str) -> str:
    """Map the model's metric wording to the sample's only ranking metric."""
    metric = (draft.get("metric") or "").strip().casefold()
    if metric in {"salary", "highest salary", "pay", "paid", "earnings", "wage"}:
        return "salary"
    if _is_salary_ranking(question):
        return "salary"
    return metric


def _plan_from_model(draft: Dict[str, Any], question: str) -> Dict[str, Any]:
    intent = draft.get("intent")
    department = _model_department(draft, question)
    metric = _model_metric(draft, question)

    if intent == "unsupported":
        return _unsupported("The request is outside the supported sample schema.")

    if intent == "top_employees":
        if draft.get("needs_clarification") or metric != "salary":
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

    if intent == "lowest_employees":
        if draft.get("needs_clarification") or metric != "salary":
            return _clarification(
                "What should 'lowest' mean? The current sample supports ranking by salary. "
                "Do you mean lowest salary?",
                "top_metric",
                question,
            )
        model_limit = draft.get("limit")
        if model_limit is None:
            model_limit = _ranking_limit(question)
        return _ready("lowest_employees_by_salary", limit=model_limit)

    if intent == "average_salary":
        if draft.get("needs_clarification") or not department:
            return _clarification(
                "Which department should I use? This prototype averages one department at a time.",
                "average_department",
                question,
            )
        return _ready("average_salary_by_department", department=department)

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


def plan_question(
    question: str,
    use_llm: bool = False,
    conversation_context: str = "",
) -> Dict[str, Any]:
    """Return a validated plan; optionally fall back to Gemini interpretation."""
    deterministic = _plan_deterministically(question)
    if not use_llm or deterministic["status"] != "unsupported":
        # Keep clear rules and explicit clarifications authoritative. Ask the
        # model only to interpret paraphrases the deterministic planner missed.
        return deterministic

    try:
        from llm_interpreter import LLMInterpreterError, interpret_question

        draft = interpret_question(
            question,
            get_schema_context(),
            conversation_context=conversation_context,
        )
        decision = _plan_from_model(draft, question)
        if decision.get("status") == "ready" and decision.get("sql"):
            is_safe, reason = validate_read_only_sql(decision["sql"], dialect="sqlite")
            if not is_safe:
                return _unsupported(reason)
        return decision
    except LLMInterpreterError as error:
        fallback = _plan_deterministically(question)
        fallback["notice"] = error.user_message
        return fallback
    except Exception:
        fallback = _plan_deterministically(question)
        fallback["notice"] = (
            "LLM interpretation was unavailable; deterministic rules were used."
        )
        return fallback
