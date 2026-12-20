"""SQLite data access with fixed, read-only query templates."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Optional

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "company.db"
SCHEMA_PATH = PROJECT_DIR / "schema.sql"

DEFAULT_LIMIT = 10
MAX_LIMIT = 50
MAX_QUERY_SECONDS = 3.0
MAX_RESULT_ROWS = 50
MAX_CELL_CHARACTERS = 2000

QUERY_SQL = {
    "average_salary_by_department": """
        SELECT AVG(e.salary) AS average_salary
        FROM employees AS e
        JOIN departments AS d ON e.department_id = d.id
        WHERE d.name = ?
    """,
    "top_employees_by_salary": """
        SELECT e.name AS employee, d.name AS department, e.salary AS salary
        FROM employees AS e
        JOIN departments AS d ON e.department_id = d.id
        ORDER BY e.salary DESC, e.name COLLATE NOCASE
        LIMIT ?
    """,
    "lowest_employees_by_salary": """
        SELECT e.name AS employee, d.name AS department, e.salary AS salary
        FROM employees AS e
        JOIN departments AS d ON e.department_id = d.id
        ORDER BY e.salary ASC, e.name COLLATE NOCASE
        LIMIT ?
    """,
    "list_employees_by_department": """
        SELECT e.name AS employee, d.name AS department, e.salary AS salary
        FROM employees AS e
        JOIN departments AS d ON e.department_id = d.id
        WHERE d.name = ?
        ORDER BY e.name COLLATE NOCASE
        LIMIT ?
    """,
    "employee_count_in_department": """
        SELECT d.name AS department, COUNT(e.id) AS employee_count
        FROM departments AS d
        LEFT JOIN employees AS e ON e.department_id = d.id
        WHERE d.name = ?
        GROUP BY d.id, d.name
    """,
    "employee_count_by_department": """
        SELECT d.name AS department, COUNT(e.id) AS employee_count
        FROM departments AS d
        LEFT JOIN employees AS e ON e.department_id = d.id
        GROUP BY d.id, d.name
        ORDER BY d.name COLLATE NOCASE
        LIMIT ?
    """,
}

_DEPARTMENT_OPERATIONS = {
    "average_salary_by_department",
    "list_employees_by_department",
    "employee_count_in_department",
}
_LIMIT_OPERATIONS = {
    "top_employees_by_salary",
    "lowest_employees_by_salary",
    "list_employees_by_department",
    "employee_count_by_department",
}


def initialize_database() -> bool:
    """Create the synthetic database once. Return True when it was created."""
    if DB_PATH.exists():
        return False
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError("The schema.sql file is missing.")
    connection = sqlite3.connect(DB_PATH)
    try:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    finally:
        connection.close()
    return True


def _open_read_only_connection() -> sqlite3.Connection:
    """Open SQLite in read-only mode and enable SQLite's query-only guard."""
    if not DB_PATH.is_file():
        raise FileNotFoundError("company.db is missing. Run python init_db.py first.")
    database_uri = f"{DB_PATH.as_uri()}?mode=ro"
    connection = sqlite3.connect(database_uri, uri=True, timeout=MAX_QUERY_SECONDS)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def get_available_departments() -> list[str]:
    with closing(_open_read_only_connection()) as connection:
        rows = connection.execute(
            "SELECT name FROM departments ORDER BY name COLLATE NOCASE"
        ).fetchall()
    return [row["name"] for row in rows]


def find_department_name(candidate: str) -> Optional[str]:
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    with closing(_open_read_only_connection()) as connection:
        row = connection.execute(
            "SELECT name FROM departments WHERE name = ? COLLATE NOCASE",
            (candidate.strip(),),
        ).fetchone()
    return row["name"] if row else None


def get_schema_context() -> str:
    """Return actual schema metadata for the optional intent interpreter."""
    tables = []
    with closing(_open_read_only_connection()) as connection:
        table_rows = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
        for table_row in table_rows:
            table_name = table_row["name"]
            quoted_name = table_name.replace('"', '""')
            columns = connection.execute(
                f'PRAGMA table_info("{quoted_name}")'
            ).fetchall()
            foreign_keys = connection.execute(
                f'PRAGMA foreign_key_list("{quoted_name}")'
            ).fetchall()
            tables.append({
                "table": table_name,
                "columns": [
                    {
                        "name": column["name"],
                        "type": column["type"],
                        "primary_key": bool(column["pk"]),
                    }
                    for column in columns
                ],
                "foreign_keys": [
                    {
                        "from": item["from"],
                        "to_table": item["table"],
                        "to": item["to"],
                    }
                    for item in foreign_keys
                ],
            })
    # Keep model context strictly structural: department names are table values,
    # not schema metadata, so they must not be included in cloud requests.
    return json.dumps({"tables": tables}, ensure_ascii=True, indent=2)


def _normalize_limit(value: Any) -> int:
    if value is None:
        return DEFAULT_LIMIT
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("The row limit must be a whole number.")
    return max(1, min(value, MAX_LIMIT))


def build_query_preview(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve a plan to an allow-listed SQL template and bound values."""
    if not isinstance(plan, dict):
        raise ValueError("The query plan must be an object.")
    operation = plan.get("operation")
    sql = QUERY_SQL.get(operation)
    if sql is None:
        raise ValueError("This query operation is not supported.")

    parameters = []
    canonical_department = None
    if operation in _DEPARTMENT_OPERATIONS:
        candidate = plan.get("department")
        canonical_department = find_department_name(candidate)
        if canonical_department is None:
            raise ValueError("The department is not present in the database schema.")
        parameters.append(canonical_department)

    limit = None
    if operation in _LIMIT_OPERATIONS:
        limit = _normalize_limit(plan.get("limit"))
        parameters.append(limit)

    return {
        "sql": sql.strip(),
        "parameters": parameters,
        "department": canonical_department,
        "limit": limit,
    }


def execute_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Run one allow-listed SELECT and return a size-bounded result object."""
    try:
        preview = build_query_preview(plan)
        deadline = time.monotonic() + MAX_QUERY_SECONDS
        with closing(_open_read_only_connection()) as connection:
            connection.set_progress_handler(
                lambda: int(time.monotonic() >= deadline), 1000
            )
            cursor = connection.execute(preview["sql"], preview["parameters"])
            raw_rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
            columns = [item[0] for item in cursor.description or []]

        has_extra_row = len(raw_rows) > MAX_RESULT_ROWS
        raw_rows = raw_rows[:MAX_RESULT_ROWS]
        result_rows = []
        truncated = has_extra_row
        for raw_row in raw_rows:
            result_row = {}
            for column in columns:
                value = raw_row[column]
                if isinstance(value, str) and len(value) > MAX_CELL_CHARACTERS:
                    value = value[:MAX_CELL_CHARACTERS] + "..."
                    truncated = True
                result_row[column] = value
            result_rows.append(result_row)

        # A result that reaches its requested cap may have more matching rows.
        if preview["limit"] is not None and len(result_rows) >= preview["limit"]:
            truncated = True

        return {
            "status": "ok" if result_rows else "empty",
            "columns": columns,
            "rows": result_rows,
            "row_count": len(result_rows),
            "truncated": truncated,
            "limit": preview["limit"],
            "safe_error": None,
        }
    except ValueError as error:
        return {
            "status": "error",
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": None,
            "safe_error": str(error),
        }
    except (sqlite3.Error, OSError):
        return {
            "status": "error",
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": None,
            "safe_error": "The database could not complete that read-only query.",
        }
