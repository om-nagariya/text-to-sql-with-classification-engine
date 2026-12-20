"""User-selected database connections with schema-only discovery and read-only queries.

The model never receives a DatabaseSession or query result. This module owns the
connection, schema metadata, SQL validation, and bounded query execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import ipaddress
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any

from sqlalchemy import (
    MetaData,
    Table,
    and_,
    bindparam,
    create_engine,
    event,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine, URL
from sqlalchemy.sql import Select
from sqlalchemy.sql.sqltypes import String

MAX_RESULT_ROWS = 50
MAX_QUERY_CHARACTERS = 12_000
QUERY_TIMEOUT_MS = 5_000
MAX_CELL_CHARACTERS = 2_000
MAX_SQLITE_UPLOAD_BYTES = 100 * 1024 * 1024
_DIALECTS = {"sqlite", "mysql", "postgresql"}

_AGGREGATES = {
    "count": func.count,
    "sum": func.sum,
    "avg": func.avg,
    "min": func.min,
    "max": func.max,
}


class DatabaseSetupError(ValueError):
    """An actionable, sanitized database setup error."""


class UnsafeQueryError(ValueError):
    """A structured query plan failed a local schema or safety check."""


@dataclass
class DatabaseSession:
    """Connection and schema metadata scoped to one Streamlit session."""

    engine: Engine
    label: str
    database_type: str
    dialect: str
    schema: dict[str, Any]
    schema_context: str
    available_schema: dict[str, Any]
    selected_table_names: list[str]
    temporary_path: str | None = None
    temporary_directory: Any = None
    connection_note: str | None = None

    def close(self) -> None:
        self.engine.dispose()
        if self.temporary_directory is not None:
            self.temporary_directory.cleanup()
            self.temporary_directory = None
        elif self.temporary_path:
            try:
                Path(self.temporary_path).unlink(missing_ok=True)
            except OSError:
                pass


def _configure_sqlite_read_only(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _query_only(dbapi_connection: Any, _connection_record: Any) -> None:
        dbapi_connection.execute("PRAGMA query_only = ON")


def _schema_type_name(column_type: Any) -> str:
    """Return only the SQL type class, never type metadata that can hold values."""
    return type(column_type).__name__.upper() if column_type is not None else "UNKNOWN"


def _inspect_schema(engine: Engine) -> dict[str, Any]:
    inspector = inspect(engine)
    default_schema = engine.dialect.default_schema_name
    if engine.dialect.name == "postgresql":
        schemas = [
            name for name in inspector.get_schema_names()
            if name != "information_schema" and not name.startswith(("pg_", "pg_toast"))
        ]
    else:
        schemas = [default_schema]
    entries: list[dict[str, Any]] = []

    for schema_name in schemas:
        table_names = inspector.get_table_names(schema=schema_name)
        view_names = inspector.get_view_names(schema=schema_name)
        for table_name in sorted(set(table_names + view_names), key=str.casefold):
            columns = inspector.get_columns(table_name, schema=schema_name)
            foreign_keys = inspector.get_foreign_keys(table_name, schema=schema_name)
            qualified_name = (
                f"{schema_name}.{table_name}"
                if engine.dialect.name == "postgresql" and schema_name
                else table_name
            )
            entries.append(
                {
                    "table": table_name,
                    "qualified_name": qualified_name,
                    "kind": "view" if table_name in view_names else "table",
                    "schema": schema_name,
                    "columns": [
                        {
                            "name": column["name"],
                            "type": _schema_type_name(column.get("type")),
                            "primary_key": bool(column.get("primary_key", False)),
                        }
                        for column in columns
                    ],
                    "foreign_keys": [
                        {
                            "from_columns": item.get("constrained_columns") or [],
                            "to_table": (
                                f"{item.get('referred_schema')}.{item.get('referred_table')}"
                                if engine.dialect.name == "postgresql"
                                and item.get("referred_schema")
                                else item.get("referred_table")
                            ),
                            "to_columns": item.get("referred_columns") or [],
                        }
                        for item in foreign_keys
                    ],
                }
            )
    entries.sort(key=lambda item: item["qualified_name"].casefold())

    if not entries:
        raise DatabaseSetupError(
            "I connected, but this database has no tables or views to ask about."
        )
    # Deliberately never inspect/sample rows: this object contains schema only.
    return {"tables": entries}


def _connection_guidance(database_type: str, error: Exception) -> str:
    """Map driver failures to useful hints without exposing entered credentials."""
    original = getattr(error, "orig", error)
    message = str(original).casefold()
    args = getattr(original, "args", ())
    code = args[0] if args and isinstance(args[0], int) else None
    sqlstate = str(getattr(original, "sqlstate", "")).upper()

    if database_type == "MySQL":
        if code in {1044, 1045, 1130, 1142, 1143} or "access denied" in message:
            return (
                "MySQL rejected the login or access. Check the username, password, "
                "database name, allowed client host, and SELECT permission on the "
                "tables you selected."
            )
        if code == 1049 or "unknown database" in message:
            return "MySQL couldn't find that database name. Check the Database name field."
        if code == 2026 or any(word in message for word in ("ssl", "tls", "certificate")):
            return (
                "MySQL TLS verification failed. For a remote server, use the hostname "
                "on its certificate and provide its CA certificate if it uses a private "
                "CA. Remote MySQL connections require verified TLS."
            )
        if code in {2002, 2003, 2005, 2006} or any(
            word in message for word in ("connection refused", "timed out", "getaddrinfo")
        ):
            return (
                "The app couldn't reach MySQL. Check that the server is running and "
                "that the host, port, firewall, and network access are correct."
            )
        if code in {2059, 2061} or "authentication plugin" in message:
            return (
                "MySQL reached the server, but its authentication method wasn't accepted. "
                "Update MySQL Connector/Python and check the account's authentication "
                "plugin in XAMPP/phpMyAdmin."
            )
        diagnostics = []
        if code is not None:
            diagnostics.append(f"MySQL error {code}")
        if sqlstate:
            diagnostics.append(f"SQLSTATE {sqlstate}")
        if not diagnostics:
            diagnostics.append(type(original).__name__)
        return (
            "MySQL could not finish reading the schema. For XAMPP, make sure MySQL is "
            "running, try host 127.0.0.1, confirm the MySQL port and database name, and "
            "use an account with permission to see and SELECT the database tables. "
            f"Safe diagnostic: {', '.join(diagnostics)}."
        )

    if database_type == "PostgreSQL":
        if sqlstate == "28P01" or "password authentication failed" in message:
            return "PostgreSQL rejected the login. Check the username and password."
        if sqlstate == "3D000" or "does not exist" in message and "database" in message:
            return "PostgreSQL couldn't find that database name. Check the Database name field."
        if sqlstate == "42501" or "permission denied" in message:
            return (
                "PostgreSQL connected, but the account lacks permission to read the "
                "selected schema or tables. Grant only the needed schema usage and SELECT access."
            )
        if any(word in message for word in ("ssl", "tls", "certificate", "pg_hba.conf")):
            return (
                "PostgreSQL TLS or host authorization failed. Check the server certificate, "
                "hostname, CA certificate, and the server's client access rules."
            )
        if any(word in message for word in ("connection refused", "timed out", "could not translate host")):
            return (
                "The app couldn't reach PostgreSQL. Check that the server is running and "
                "that the host, port, firewall, and network access are correct."
            )

    return (
        "I couldn't connect or read the schema. Check the file or connection details, "
        "network access, and that the account can read table metadata."
    )


def _is_loopback_host(host: str) -> bool:
    """Permit non-TLS MySQL only for an explicitly local loopback host."""
    normalized = host.strip().strip("[]").casefold()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _session_from_engine(
    engine: Engine,
    *,
    label: str,
    database_type: str,
    temporary_path: str | None = None,
) -> DatabaseSession:
    dialect = engine.dialect.name
    if dialect not in _DIALECTS:
        engine.dispose()
        raise DatabaseSetupError(
            "This prototype currently supports SQLite, MySQL, and PostgreSQL."
        )
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        schema = _inspect_schema(engine)
    except DatabaseSetupError:
        engine.dispose()
        raise
    except Exception as error:
        engine.dispose()
        raise DatabaseSetupError(_connection_guidance(database_type, error)) from None

    schema_context = json.dumps(schema, ensure_ascii=True, indent=2)
    return DatabaseSession(
        engine=engine,
        label=label,
        database_type=database_type,
        dialect=dialect,
        schema=schema,
        schema_context=schema_context,
        available_schema=schema,
        selected_table_names=[
            table.get("qualified_name", table["table"])
            for table in schema["tables"]
        ],
        temporary_path=temporary_path,
    )


def select_schema_tables(session: DatabaseSession, names: list[str]) -> None:
    """Limit future prompts and generated SQL to the user's selected tables."""
    available = {
        table.get("qualified_name", table["table"]): table
        for table in session.available_schema.get("tables", [])
    }
    selected_names = list(dict.fromkeys(name for name in names if name in available))
    if not selected_names:
        raise DatabaseSetupError("Select at least one table or view for questions.")
    selected_set = set(selected_names)
    selected_tables = []
    for name in selected_names:
        table = dict(available[name])
        table["columns"] = list(table.get("columns", []))
        table["foreign_keys"] = [
            relation
            for relation in table.get("foreign_keys", [])
            if relation.get("to_table") in selected_set
        ]
        selected_tables.append(table)
    session.schema = {"tables": selected_tables}
    session.schema_context = json.dumps(session.schema, ensure_ascii=True, indent=2)
    session.selected_table_names = selected_names


def connect_sqlite_file(path: str | Path, label: str | None = None) -> DatabaseSession:
    """Open an existing SQLite file with SQLite URI mode=ro."""
    database_path = Path(path).expanduser().resolve()
    if not database_path.is_file():
        raise DatabaseSetupError("That SQLite file does not exist or is not a file.")
    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(
            f"{database_path.as_uri()}?mode=ro",
            uri=True,
            check_same_thread=False,
            timeout=5,
        ),
        pool_pre_ping=True,
    )
    _configure_sqlite_read_only(engine)
    return _session_from_engine(
        engine,
        label=label or database_path.name,
        database_type="SQLite",
    )


def connect_uploaded_sqlite(contents: bytes, filename: str) -> DatabaseSession:
    """Stage an uploaded SQLite file locally, then open it in read-only mode."""
    if not contents:
        raise DatabaseSetupError("Choose a non-empty SQLite database file first.")
    if len(contents) > MAX_SQLITE_UPLOAD_BYTES:
        raise DatabaseSetupError("SQLite uploads are limited to 100 MB.")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".db", ".sqlite", ".sqlite3"}:
        raise DatabaseSetupError("Upload a .db, .sqlite, or .sqlite3 file.")

    temporary_directory = tempfile.TemporaryDirectory(prefix="text2sql_")
    temporary_path = str(Path(temporary_directory.name) / f"uploaded{suffix}")
    try:
        Path(temporary_path).write_bytes(contents)
        session = connect_sqlite_file(temporary_path, label=filename)
        session.temporary_path = temporary_path
        session.temporary_directory = temporary_directory
        return session
    except Exception:
        temporary_directory.cleanup()
        raise


def connect_sample_database() -> DatabaseSession:
    """Open the bundled training database, creating it if this is first launch."""
    from database import DB_PATH, initialize_database

    initialize_database()
    session = connect_sqlite_file(DB_PATH, label="Sample company database")
    session.database_type = "Sample SQLite"
    return session


def connect_server_database(
    database_type: str,
    *,
    host: str,
    port: int,
    database: str,
    username: str,
    password: str,
    ca_file: str | None = None,
) -> DatabaseSession:
    """Connect to MySQL or PostgreSQL. Credentials remain in this app session."""
    clean_host = host.strip()
    clean_database = database.strip()
    clean_username = username.strip()
    if not all((clean_host, clean_database, clean_username)):
        raise DatabaseSetupError("Enter the host, database name, and username.")

    if database_type == "MySQL":
        connect_args: dict[str, Any] = {"connection_timeout": 5}
        if _is_loopback_host(clean_host):
            connect_args["ssl_disabled"] = True
        else:
            ca_path_value = None
            if ca_file and ca_file.strip():
                ca_path = Path(ca_file).expanduser().resolve()
                if not ca_path.is_file():
                    raise DatabaseSetupError("The MySQL CA certificate file was not found.")
                ca_path_value = str(ca_path)
            if ca_path_value:
                connect_args["ssl_ca"] = ca_path_value
            connect_args["ssl_verify_cert"] = True
            connect_args["ssl_verify_identity"] = True
        url = URL.create(
            "mysql+mysqlconnector",
            username=clean_username,
            password=password,
            host=clean_host,
            port=port,
            database=clean_database,
            query={"charset": "utf8mb4"},
        )
        dialect_type = "MySQL"
    elif database_type == "PostgreSQL":
        ssl_options = {"sslmode": "verify-full"}
        if ca_file and ca_file.strip():
            ca_path = Path(ca_file).expanduser().resolve()
            if not ca_path.is_file():
                raise DatabaseSetupError("The PostgreSQL CA certificate file was not found.")
            ssl_options["sslrootcert"] = str(ca_path)
        url = URL.create(
            "postgresql+psycopg",
            username=clean_username,
            password=password,
            host=clean_host,
            port=port,
            database=clean_database,
            query=ssl_options,
        )
        connect_args = {"connect_timeout": 5}
        dialect_type = "PostgreSQL"
    else:
        raise DatabaseSetupError("Choose SQLite, MySQL, or PostgreSQL.")

    try:
        engine = create_engine(
            url,
            connect_args=connect_args,
            pool_pre_ping=True,
            pool_recycle=900,
        )
    except Exception:
        raise DatabaseSetupError(
            f"The {database_type} driver is not installed. Reinstall the project "
            "requirements, then try again."
        ) from None
    return _session_from_engine(
        engine,
        label=f"{clean_database} on {clean_host}",
        database_type=dialect_type,
    )


def _schema_tables(schema: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    by_qualified: dict[str, dict[str, Any]] = {}
    by_short: dict[str, list[str]] = {}
    for entry in schema.get("tables", []):
        short_name = entry.get("table")
        qualified_name = entry.get("qualified_name", short_name)
        if not isinstance(short_name, str) or not isinstance(qualified_name, str):
            continue
        key = qualified_name.casefold()
        by_qualified[key] = entry
        by_short.setdefault(short_name.casefold(), []).append(key)
    return by_qualified, by_short


def _resolve_table_name(
    name: Any,
    by_qualified: dict[str, dict[str, Any]],
    by_short: dict[str, list[str]],
) -> str:
    if not isinstance(name, str) or not name.strip():
        raise UnsafeQueryError("A table name is missing from the query plan.")
    candidate = name.strip().casefold()
    if candidate in by_qualified:
        return candidate
    matches = by_short.get(candidate, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise UnsafeQueryError(
            f"The table name {name!r} is ambiguous. Use its schema-qualified name."
        )
    raise UnsafeQueryError(f"The table {name!r} is not in the selected schema.")


def _resolve_column(
    reference: Any,
    *,
    by_qualified: dict[str, dict[str, Any]],
    by_short: dict[str, list[str]],
    reflected: dict[str, Table],
    allowed_tables: set[str],
) -> tuple[str, Any]:
    if not isinstance(reference, dict):
        raise UnsafeQueryError("A column reference in the query plan is invalid.")
    table_key = _resolve_table_name(reference.get("table"), by_qualified, by_short)
    if table_key not in allowed_tables:
        raise UnsafeQueryError("Every referenced table must be listed in the query plan.")
    column_name = reference.get("column")
    if not isinstance(column_name, str) or not column_name.strip():
        raise UnsafeQueryError("A column name is missing from the query plan.")
    columns = [
        column for column in reflected[table_key].columns
        if column.name.casefold() == column_name.strip().casefold()
    ]
    if len(columns) != 1:
        raise UnsafeQueryError(
            f"The column {column_name!r} is not in table "
            f"{by_qualified[table_key].get('qualified_name', by_qualified[table_key]['table'])!r}."
        )
    return table_key, columns[0]


def _validate_join(
    join: dict[str, Any],
    *,
    by_qualified: dict[str, dict[str, Any]],
    by_short: dict[str, list[str]],
    allowed_tables: set[str],
) -> tuple[str, tuple[str, ...], str, tuple[str, ...]]:
    left = _resolve_table_name(join.get("left_table"), by_qualified, by_short)
    right = _resolve_table_name(join.get("right_table"), by_qualified, by_short)
    if left == right or left not in allowed_tables or right not in allowed_tables:
        raise UnsafeQueryError("A join must connect two different tables in the query plan.")

    left_columns = tuple(str(value).casefold() for value in join.get("left_columns", []))
    right_columns = tuple(str(value).casefold() for value in join.get("right_columns", []))
    if not left_columns or len(left_columns) != len(right_columns):
        raise UnsafeQueryError("The join columns do not form a valid relationship.")

    for source_key, source_entry in by_qualified.items():
        if source_key not in allowed_tables:
            continue
        for foreign_key in source_entry.get("foreign_keys", []):
            target_name = foreign_key.get("to_table")
            if not target_name:
                continue
            try:
                target_key = _resolve_table_name(target_name, by_qualified, by_short)
            except UnsafeQueryError:
                continue
            source_columns = tuple(
                str(value).casefold() for value in foreign_key.get("from_columns", [])
            )
            target_columns = tuple(
                str(value).casefold() for value in foreign_key.get("to_columns", [])
            )
            if not source_columns or len(source_columns) != len(target_columns):
                continue

            if source_key == left and target_key == right:
                if left_columns == source_columns and right_columns == target_columns:
                    return left, left_columns, right, right_columns
            elif source_key == right and target_key == left:
                if left_columns == target_columns and right_columns == source_columns:
                    return left, left_columns, right, right_columns

    raise UnsafeQueryError(
        "The proposed join doesn't match a foreign-key relationship in the selected schema."
    )


def _coerce_filter_value(column: Any, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and len(value) > MAX_CELL_CHARACTERS:
        raise UnsafeQueryError("A filter value is too long.")
    try:
        target_type = column.type.python_type
    except (AttributeError, NotImplementedError):
        return value

    try:
        if target_type is str:
            return value if isinstance(value, str) else str(value)
        if target_type is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().casefold() in {"true", "yes", "1"}:
                return True
            if isinstance(value, str) and value.strip().casefold() in {"false", "no", "0"}:
                return False
            raise ValueError
        if target_type is int:
            if isinstance(value, bool):
                raise ValueError
            return int(value)
        if target_type is float:
            if isinstance(value, bool):
                raise ValueError
            converted = float(value)
            if not math.isfinite(converted):
                raise ValueError
            return converted
        if target_type is Decimal:
            converted = Decimal(str(value))
            if not converted.is_finite():
                raise ValueError
            return converted
        if target_type is datetime:
            return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        if target_type is date:
            if isinstance(value, datetime):
                return value.date()
            return value if isinstance(value, date) else date.fromisoformat(str(value))
        return value
    except (ValueError, TypeError, InvalidOperation):
        raise UnsafeQueryError(
            f"The filter value doesn't match the type of column {column.name!r}."
        ) from None


def _filter_expression(column: Any, filter_item: dict[str, Any], index: int) -> Any:
    operator = filter_item.get("operator")
    value = filter_item.get("value")
    if operator == "is_null":
        return column.is_(None)
    if operator == "is_not_null":
        return column.is_not(None)
    value = _coerce_filter_value(column, value)
    if value is None:
        raise UnsafeQueryError("Choose a value for this filter.")

    if operator in {"contains", "starts_with", "ends_with"}:
        if not isinstance(column.type, String) or not isinstance(value, str):
            raise UnsafeQueryError("Text matching can only be used with text columns.")
        if operator == "contains":
            return column.contains(value, autoescape=True)
        if operator == "starts_with":
            return column.startswith(value, autoescape=True)
        return column.endswith(value, autoescape=True)

    parameter = bindparam(f"filter_{index}", value=value, type_=column.type)
    comparisons = {
        "eq": lambda: column == parameter,
        "neq": lambda: column != parameter,
        "gt": lambda: column > parameter,
        "gte": lambda: column >= parameter,
        "lt": lambda: column < parameter,
        "lte": lambda: column <= parameter,
    }
    if operator not in comparisons:
        raise UnsafeQueryError("This filter operator isn't supported.")
    return comparisons[operator]()


def _reflected_column(table: Table, name: str) -> Any:
    matches = [column for column in table.columns if column.name.casefold() == name.casefold()]
    if len(matches) != 1:
        raise UnsafeQueryError("A foreign-key column changed since schema inspection.")
    return matches[0]


def _unique_label(column: Any, table_name: str, used: set[str]) -> str:
    label = column.name
    if label.casefold() in used:
        label = f"{table_name.replace('.', '_')}_{column.name}"
    used.add(label.casefold())
    return label


def build_safe_query_plan(
    session: DatabaseSession,
    draft: dict[str, Any],
    *,
    requested_limit: int = 10,
) -> dict[str, Any]:
    """Validate a structured model plan and build SQLAlchemy SELECT expressions.

    The model supplies only schema names, operations, filters, and values. SQL
    syntax, identifiers, joins, and bind parameters are constructed locally.
    """
    if not isinstance(draft, dict):
        raise UnsafeQueryError("The model query plan isn't a valid object.")
    if draft.get("needs_clarification"):
        return {
            "status": "needs_clarification",
            "message": draft.get("clarification") or "What detail should I use?",
        }
    intent = draft.get("intent")
    if intent == "unsupported":
        return {
            "status": "unsupported",
            "message": draft.get("clarification")
            or "The selected schema doesn't contain the information needed for that request.",
        }
    if intent not in {"select", "count", "aggregate", "grouped_aggregate"}:
        raise UnsafeQueryError("The requested query type isn't supported.")
    if intent != "select" and draft.get("distinct"):
        raise UnsafeQueryError("Distinct selection is only supported for row lists.")
    if intent == "select" and (draft.get("aggregate") or draft.get("group_by")):
        raise UnsafeQueryError("A row list can't include aggregate fields or grouping.")
    if intent == "count" and (
        draft.get("columns") or draft.get("group_by") or draft.get("aggregate")
    ):
        raise UnsafeQueryError("Use grouped_aggregate for a grouped count.")
    if intent == "aggregate" and (draft.get("columns") or draft.get("group_by")):
        raise UnsafeQueryError("A simple aggregate can't include row or group fields.")
    if intent == "grouped_aggregate" and draft.get("columns"):
        raise UnsafeQueryError("A grouped aggregate can't include extra row fields.")

    by_qualified, by_short = _schema_tables(session.schema)
    raw_table_names = draft.get("tables")
    if not isinstance(raw_table_names, list) or not raw_table_names:
        raise UnsafeQueryError("The plan must name at least one table.")
    if len(raw_table_names) > 8:
        raise UnsafeQueryError("The plan uses too many tables. Select fewer tables.")
    table_keys = [
        _resolve_table_name(name, by_qualified, by_short) for name in raw_table_names
    ]
    if len(set(table_keys)) != len(table_keys):
        raise UnsafeQueryError("The same table appears more than once in the plan.")
    allowed_tables = set(table_keys)

    columns = draft.get("columns") or []
    filters = draft.get("filters") or []
    joins = draft.get("joins") or []
    group_by = draft.get("group_by") or []
    order_by = draft.get("order_by") or []
    if len(columns) > 20 or len(filters) > 10 or len(joins) > 7:
        raise UnsafeQueryError("The query plan is too large. Ask a narrower question.")
    if len(group_by) > 10 or len(order_by) > 10:
        raise UnsafeQueryError("The query plan has too many grouped or sorted fields.")

    reflected: dict[str, Table] = {}
    metadata = MetaData()
    for key in table_keys:
        entry = by_qualified[key]
        try:
            reflected[key] = Table(
                entry["table"],
                metadata,
                schema=entry.get("schema"),
                autoload_with=session.engine,
            )
        except Exception:
            raise UnsafeQueryError(
                "A selected table changed or could not be read. Refresh the schema and retry."
            ) from None

    validated_joins = [
        _validate_join(
            join,
            by_qualified=by_qualified,
            by_short=by_short,
            allowed_tables=allowed_tables,
        )
        for join in joins
    ]
    joined = {table_keys[0]}
    from_clause = reflected[table_keys[0]]
    pending_joins = list(validated_joins)
    while pending_joins:
        progress = False
        next_pending = []
        for left, left_columns, right, right_columns in pending_joins:
            left_joined, right_joined = left in joined, right in joined
            if left_joined == right_joined:
                if left_joined:
                    raise UnsafeQueryError("The query plan includes a duplicate or cyclic join.")
                next_pending.append((left, left_columns, right, right_columns))
                continue
            source_key, target_key = (left, right) if left_joined else (right, left)
            source_columns, target_columns = (
                (left_columns, right_columns) if left_joined
                else (right_columns, left_columns)
            )
            source_table = reflected[source_key]
            target_table = reflected[target_key]
            conditions = [
                _reflected_column(source_table, source_column)
                == _reflected_column(target_table, target_column)
                for source_column, target_column in zip(source_columns, target_columns)
            ]
            from_clause = from_clause.join(target_table, and_(*conditions))
            joined.add(target_key)
            progress = True
        if not progress:
            raise UnsafeQueryError(
                "The selected tables are not connected by the joins in the plan."
            )
        pending_joins = next_pending
    if joined != allowed_tables:
        raise UnsafeQueryError(
            "The plan didn't provide a validated foreign-key join for every table."
        )

    resolved_columns = [
        _resolve_column(
            reference,
            by_qualified=by_qualified,
            by_short=by_short,
            reflected=reflected,
            allowed_tables=allowed_tables,
        )
        for reference in columns
    ]
    resolved_groups = [
        _resolve_column(
            reference,
            by_qualified=by_qualified,
            by_short=by_short,
            reflected=reflected,
            allowed_tables=allowed_tables,
        )
        for reference in group_by
    ]
    selected_expressions = []
    used_labels: set[str] = set()
    if intent == "select":
        if not resolved_columns:
            resolved_columns = [
                (table_keys[0], column)
                for column in list(reflected[table_keys[0]].columns)[:20]
            ]
        for key, column in resolved_columns:
            label = _unique_label(column, by_qualified[key].get("qualified_name", key), used_labels)
            selected_expressions.append(column.label(label))
        statement = select(*selected_expressions).select_from(from_clause)
        if draft.get("distinct"):
            statement = statement.distinct()
    elif intent == "count":
        aggregate_table_name = draft.get("aggregate_table")
        aggregate_column_name = draft.get("aggregate_column")
        if aggregate_column_name:
            key, column = _resolve_column(
                {"table": aggregate_table_name, "column": aggregate_column_name},
                by_qualified=by_qualified,
                by_short=by_short,
                reflected=reflected,
                allowed_tables=allowed_tables,
            )
            count_expression = func.count(column)
        else:
            count_expression = func.count()
        statement = select(count_expression.label("count")).select_from(from_clause)
    else:
        aggregate_name = draft.get("aggregate")
        aggregate_table_name = draft.get("aggregate_table")
        aggregate_column_name = draft.get("aggregate_column")
        aggregate_function = _AGGREGATES.get(aggregate_name)
        if aggregate_function is None:
            raise UnsafeQueryError("Choose a supported aggregate: count, sum, average, minimum, or maximum.")
        if aggregate_column_name:
            _, aggregate_column = _resolve_column(
                {"table": aggregate_table_name, "column": aggregate_column_name},
                by_qualified=by_qualified,
                by_short=by_short,
                reflected=reflected,
                allowed_tables=allowed_tables,
            )
            aggregate_expression = aggregate_function(aggregate_column)
        elif aggregate_name == "count":
            aggregate_expression = aggregate_function()
        else:
            raise UnsafeQueryError("That aggregate needs a column from the selected schema.")

        aggregate_expression = aggregate_expression.label("aggregate_value")
        if intent == "grouped_aggregate":
            if not resolved_groups:
                raise UnsafeQueryError("Choose at least one field to group by.")
            for key, column in resolved_groups:
                label = _unique_label(column, by_qualified[key].get("qualified_name", key), used_labels)
                selected_expressions.append(column.label(label))
            statement = (
                select(*selected_expressions, aggregate_expression)
                .select_from(from_clause)
                .group_by(*(column for _, column in resolved_groups))
            )
        else:
            if resolved_groups:
                raise UnsafeQueryError("A simple aggregate can't include grouping fields.")
            statement = select(aggregate_expression).select_from(from_clause)

    for index, filter_item in enumerate(filters):
        key, column = _resolve_column(
            filter_item,
            by_qualified=by_qualified,
            by_short=by_short,
            reflected=reflected,
            allowed_tables=allowed_tables,
        )
        predicate = _filter_expression(column, filter_item, index)
        statement = statement.where(predicate)

    resolved_group_ids = {
        (key, column.name.casefold()) for key, column in resolved_groups
    }
    for reference in order_by:
        if (
            intent == "grouped_aggregate"
            and reference.get("table") == "__aggregate__"
            and reference.get("column") == "aggregate_value"
        ):
            order_expression = aggregate_expression
        else:
            key, column = _resolve_column(
                reference,
                by_qualified=by_qualified,
                by_short=by_short,
                reflected=reflected,
                allowed_tables=allowed_tables,
            )
            order_expression = column
            if intent == "grouped_aggregate" and (
                key, column.name.casefold()
            ) not in resolved_group_ids:
                raise UnsafeQueryError(
                    "A grouped result can only be sorted by a group field or its aggregate."
                )
        statement = statement.order_by(
            order_expression.asc()
            if reference.get("direction") == "asc"
            else order_expression.desc()
        )

    requested_cap = (
        requested_limit
        if isinstance(requested_limit, int) and not isinstance(requested_limit, bool)
        else 10
    )
    cap = max(1, min(requested_cap, MAX_RESULT_ROWS))
    requested_plan_limit = draft.get("limit")
    if requested_plan_limit is not None:
        if isinstance(requested_plan_limit, bool) or not isinstance(requested_plan_limit, int):
            raise UnsafeQueryError("The requested row count must be a whole number.")
        cap = min(cap, max(1, requested_plan_limit))
    statement = statement.limit(cap)
    compiled = statement.compile(dialect=session.engine.dialect)
    return {
        "status": "ready",
        "summary": draft.get("summary") or "Read the requested data",
        "plan": {"operation": "custom_query", "limit": cap, "tables": table_keys},
        "statement": statement,
        "sql": str(compiled),
        "parameters": compiled.params,
    }


def execute_read_only_query(
    session: DatabaseSession,
    statement: Select,
    *,
    row_limit: int = 10,
) -> dict[str, Any]:
    """Execute only a locally constructed SQLAlchemy SELECT."""
    if not isinstance(statement, Select):
        return {
            "status": "error",
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": None,
            "safe_error": "The query wasn't built by the application's safe query planner.",
        }
    cap = (
        row_limit
        if isinstance(row_limit, int) and not isinstance(row_limit, bool)
        else 10
    )
    cap = max(1, min(cap, MAX_RESULT_ROWS))
    statement = statement.limit(cap)

    try:
        with session.engine.connect() as connection:
            if session.dialect in {"mysql", "postgresql"}:
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                if session.dialect == "postgresql":
                    connection.exec_driver_sql(
                        f"SET LOCAL statement_timeout = '{QUERY_TIMEOUT_MS}ms'"
                    )
                else:
                    connection.exec_driver_sql(
                        f"SET SESSION MAX_EXECUTION_TIME = {QUERY_TIMEOUT_MS}"
                    )
            elif session.dialect == "sqlite":
                raw_connection = connection.connection.driver_connection
                deadline = time.monotonic() + QUERY_TIMEOUT_MS / 1000
                raw_connection.set_progress_handler(
                    lambda: int(time.monotonic() >= deadline), 1000
                )

            try:
                result = connection.execute(statement)
                rows = []
                for record in result.mappings().fetchmany(cap + 1):
                    row = {}
                    for key, value in record.items():
                        if isinstance(value, str) and len(value) > MAX_CELL_CHARACTERS:
                            value = value[:MAX_CELL_CHARACTERS] + "…"
                        elif isinstance(value, (bytes, bytearray, memoryview)):
                            value = f"[binary value omitted; {len(value)} bytes]"
                        row[key] = value
                    rows.append(row)
            finally:
                if session.dialect == "sqlite":
                    connection.connection.driver_connection.set_progress_handler(None, 0)

        truncated = len(rows) > cap
        rows = rows[:cap]
        return {
            "status": "ok" if rows else "empty",
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "limit": cap,
        }
    except Exception:
        return {
            "status": "error",
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": cap,
            "safe_error": (
                "The database couldn't run this read-only query. Check its preview "
                "and try a simpler question. No query results were sent to the model."
            ),
        }


def execute_read_only_sql(
    session: DatabaseSession,
    sql: str,
    *,
    row_limit: int = 10,
) -> dict[str, Any]:
    """Validate and execute a single read-only SQL query safely.

    Blocks destructive statements before execution, enforces read-only database
    guards and timeouts, and bounds returned rows.
    """
    from planner import validate_read_only_sql

    is_safe, reason = validate_read_only_sql(sql, dialect=session.dialect)
    if not is_safe:
        return {
            "status": "error",
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": None,
            "safe_error": reason,
            "raw_error": reason,
            "blocked": True,
        }

    cap = (
        row_limit
        if isinstance(row_limit, int) and not isinstance(row_limit, bool)
        else 10
    )
    cap = max(1, min(cap, MAX_RESULT_ROWS))
    cleaned_sql = sql.strip().rstrip(";").strip()

    try:
        with session.engine.connect() as connection:
            if session.dialect in {"mysql", "postgresql"}:
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                if session.dialect == "postgresql":
                    connection.exec_driver_sql(
                        f"SET LOCAL statement_timeout = '{QUERY_TIMEOUT_MS}ms'"
                    )
                else:
                    connection.exec_driver_sql(
                        f"SET SESSION MAX_EXECUTION_TIME = {QUERY_TIMEOUT_MS}"
                    )
            elif session.dialect == "sqlite":
                raw_connection = connection.connection.driver_connection
                deadline = time.monotonic() + QUERY_TIMEOUT_MS / 1000
                raw_connection.set_progress_handler(
                    lambda: int(time.monotonic() >= deadline), 1000
                )

            try:
                result = connection.execute(text(cleaned_sql))
                rows = []
                for record in result.mappings().fetchmany(cap + 1):
                    row = {}
                    for key, value in record.items():
                        if isinstance(value, str) and len(value) > MAX_CELL_CHARACTERS:
                            value = value[:MAX_CELL_CHARACTERS] + "…"
                        elif isinstance(value, (bytes, bytearray, memoryview)):
                            value = f"[binary value omitted; {len(value)} bytes]"
                        row[key] = value
                    rows.append(row)
            finally:
                if session.dialect == "sqlite":
                    connection.connection.driver_connection.set_progress_handler(None, 0)

        truncated = len(rows) > cap
        rows = rows[:cap]
        return {
            "status": "ok" if rows else "empty",
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "limit": cap,
            "safe_error": None,
            "raw_error": None,
        }
    except Exception as error:
        orig = getattr(error, "orig", error)
        raw_error = str(orig).strip()[:300]
        return {
            "status": "error",
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "limit": cap,
            "safe_error": (
                "The database couldn't run this read-only query. Check the generated SQL "
                "or rephrase your question."
            ),
            "raw_error": raw_error,
            "blocked": False,
        }
