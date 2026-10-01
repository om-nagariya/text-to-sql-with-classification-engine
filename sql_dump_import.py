"""Import a safe subset of MySQL SQL dumps into a temporary SQLite database.

Uploaded SQL is parsed into SQLGlot expressions. The original script is never
executed: local code builds table DDL from validated CREATE TABLE expressions
and inserts literal row values through SQLite bound parameters.
"""

from __future__ import annotations

import codecs
from decimal import Decimal, InvalidOperation
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any

from sqlglot import exp, parse
from sqlglot.errors import ErrorLevel


MAX_SQL_DUMP_BYTES = 50 * 1024 * 1024
MAX_SQL_STATEMENTS = 10_000
MAX_SQL_TABLES = 500
MAX_IMPORTED_ROWS = 500_000
MAX_SQL_CELL_LENGTH = 2_000_000
_ALTER_KEY_TOGGLE = re.compile(
    r"^ALTER\s+TABLE\s+.+\s+(?:ENABLE|DISABLE)\s+KEYS$", re.IGNORECASE
)
_ALTER_DATABASE_PROPERTY = re.compile(
    r"^ALTER\s+(?:DATABASE|SCHEMA)\b", re.IGNORECASE
)


class SqlDumpImportError(ValueError):
    """A safe, user-facing import error with no SQL or row values included."""


def _table_from(expression: Any) -> exp.Table:
    if isinstance(expression, exp.Schema):
        expression = expression.this
    if not isinstance(expression, exp.Table) or not expression.name:
        raise SqlDumpImportError(
            "The SQL dump has a table statement this importer can't read."
        )
    return expression


def _unqualify_tables(expression: exp.Expression) -> None:
    """Import every dump table into this isolated SQLite database."""
    for table in expression.find_all(exp.Table):
        table.set("catalog", None)
        table.set("db", None)


def _identifier_sql(name: str) -> str:
    if not name or "\x00" in name:
        raise SqlDumpImportError("The SQL dump contains an invalid identifier.")
    return '"' + name.replace('"', '""') + '"'


def _table_key(name: str) -> str:
    if name.casefold().startswith("sqlite_"):
        raise SqlDumpImportError("The SQL dump uses a reserved SQLite table name.")
    return name.casefold()


def _literal_value(value: exp.Expression) -> Any:
    if isinstance(value, exp.Null):
        return None
    if isinstance(value, exp.Boolean):
        return str(value.this).casefold() in {"true", "1"}
    if isinstance(value, exp.Literal):
        raw = str(value.this)
        if len(raw) > MAX_SQL_CELL_LENGTH:
            raise SqlDumpImportError("A value in the SQL dump is too large to import.")
        if value.is_string:
            return raw
        if value.is_number:
            try:
                number = Decimal(raw)
            except InvalidOperation:
                raise SqlDumpImportError("A numeric value in the SQL dump is invalid.") from None
            if not number.is_finite():
                raise SqlDumpImportError("A numeric value in the SQL dump is invalid.")
            if number == number.to_integral_value():
                integer = int(number)
                if -(2**63) <= integer <= 2**63 - 1:
                    return integer
                raise SqlDumpImportError(
                    "A number is outside the range this local SQLite importer supports."
                )
            return float(number)
    if isinstance(value, exp.Neg):
        inner = _literal_value(value.this)
        if isinstance(inner, bool) or not isinstance(inner, (int, float)):
            raise SqlDumpImportError("The SQL dump contains a non-literal row value.")
        return -inner
    raise SqlDumpImportError(
        "The dump includes a value that isn't a plain literal. Re-export table data "
        "as INSERT ... VALUES statements."
    )


def _constraint_kind(constraint: exp.Expression) -> set[type[exp.Expression]]:
    return {type(node) for node in constraint.walk()}


def _statement_category(statement: exp.Expression) -> str:
    if isinstance(statement, exp.Create):
        return f"CREATE {statement.kind or 'object'} statement"
    if isinstance(statement, exp.Alter):
        return f"ALTER {statement.kind or 'object'} statement"
    if isinstance(statement, exp.Command):
        return "MySQL command"
    return f"{type(statement).__name__} statement"


def _is_ignored_dump_wrapper(statement: exp.Expression) -> bool:
    if isinstance(statement, exp.Semicolon):
        # SQL exports can contain repeated/standalone separators between sections.
        return True
    if isinstance(statement, (exp.Set, exp.Use, exp.Transaction, exp.Commit, exp.Rollback)):
        return True
    if isinstance(statement, exp.Drop):
        return statement.kind in {
            "TABLE", "DATABASE", "SCHEMA", "INDEX", "VIEW", "TRIGGER",
            "PROCEDURE", "FUNCTION", "EVENT",
        }
    if isinstance(statement, exp.Create):
        return statement.kind in {"DATABASE", "SCHEMA", "INDEX"}
    if isinstance(statement, exp.Command):
        command = str(statement.this).strip().upper()
        if command in {"LOCK TABLES", "UNLOCK TABLES", "DELIMITER"}:
            return True
        full_command = statement.sql(dialect="mysql").strip().rstrip(";")
        return bool(
            _ALTER_KEY_TOGGLE.fullmatch(full_command)
            or _ALTER_DATABASE_PROPERTY.match(full_command)
        )
    return False


def _parse_dump(contents: bytes) -> list[exp.Expression]:
    if not contents:
        raise SqlDumpImportError("Choose a non-empty MySQL SQL dump.")
    if len(contents) > MAX_SQL_DUMP_BYTES:
        raise SqlDumpImportError("MySQL SQL dump uploads are limited to 50 MB.")
    source = _decode_dump_text(contents)

    parser_logger = logging.getLogger("sqlglot")
    previously_disabled = parser_logger.disabled
    parser_logger.disabled = True
    try:
        statements = parse(source, read="mysql", error_level=ErrorLevel.RAISE)
    except Exception:
        raise SqlDumpImportError(
            "I couldn't parse this MySQL dump. Export a standard MySQL .sql file "
            "from phpMyAdmin with table structure and, if needed, its data."
        ) from None
    finally:
        parser_logger.disabled = previously_disabled

    usable = [statement for statement in statements if statement is not None]
    if not usable:
        raise SqlDumpImportError("The uploaded SQL dump contains no statements.")
    if len(usable) > MAX_SQL_STATEMENTS:
        raise SqlDumpImportError("The SQL dump contains too many statements to import.")
    return usable


def _decode_dump_text(contents: bytes) -> str:
    """Decode common phpMyAdmin/Windows export encodings without losing text."""
    bom_encodings = (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    )
    for bom, encoding in bom_encodings:
        if contents.startswith(bom):
            try:
                return contents.decode(encoding)
            except UnicodeDecodeError:
                raise SqlDumpImportError(
                    "The SQL dump's text encoding is damaged. Re-export it from phpMyAdmin and try again."
                ) from None

    try:
        return contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass

    # UTF-16 exports without a BOM have a strong alternating-NUL pattern.
    even_bytes = contents[0::2]
    odd_bytes = contents[1::2]
    even_nuls = even_bytes.count(0)
    odd_nuls = odd_bytes.count(0)
    if max(even_nuls, odd_nuls) > len(contents) // 12:
        encoding = "utf-16-be" if even_nuls > odd_nuls else "utf-16-le"
        try:
            return contents.decode(encoding)
        except UnicodeDecodeError:
            pass

    # MySQL's latin1 and common Windows SQL exports are often cp1252.
    for encoding in ("cp1252", "latin-1"):
        try:
            return contents.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise SqlDumpImportError(
        "The SQL dump uses an unsupported text encoding. Export it as UTF-8 or UTF-16 and try again."
    )


def _collect_schema(
    statements: list[exp.Expression],
) -> tuple[dict[str, tuple[str, exp.Create]], list[exp.Alter], list[exp.Insert]]:
    creates: dict[str, tuple[str, exp.Create]] = {}
    alters: list[exp.Alter] = []
    inserts: list[exp.Insert] = []

    for statement in statements:
        if _is_ignored_dump_wrapper(statement):
            continue
        if isinstance(statement, exp.Create):
            if statement.kind in {"VIEW", "TRIGGER", "PROCEDURE", "FUNCTION", "EVENT"}:
                # These objects aren't needed for read-only table questions and
                # aren't recreated in the temporary SQLite copy.
                continue
            if statement.kind != "TABLE" or statement.expression is not None:
                raise SqlDumpImportError(
                    "This importer supports CREATE TABLE statements, but not views, "
                    "routines, or CREATE TABLE AS SELECT."
                )
            create = statement.copy()
            if not isinstance(create.this, exp.Schema) or not isinstance(create.this.this, exp.Table):
                raise SqlDumpImportError(
                    "The dump contains a CREATE TABLE form this importer can't convert."
                )
            table = _table_from(create.this.this)
            name = table.name
            key = _table_key(name)
            if key in creates:
                raise SqlDumpImportError("The SQL dump defines the same table more than once.")
            _unqualify_tables(create)
            # MySQL storage-engine, charset, and AUTO_INCREMENT options have no
            # use in this read-only local SQLite copy.
            create.set("properties", None)
            create.set("indexes", [])
            for column in create.this.expressions:
                if not isinstance(column, exp.ColumnDef):
                    continue
                constraints = column.args.get("constraints") or []
                column.set(
                    "constraints",
                    [
                        item for item in constraints
                        if not (
                            isinstance(item, exp.ColumnConstraint)
                            and isinstance(item.args.get("kind"), exp.AutoIncrementColumnConstraint)
                        )
                    ],
                )
            creates[key] = (name, create)
            if len(creates) > MAX_SQL_TABLES:
                raise SqlDumpImportError("The SQL dump defines too many tables to import.")
            continue
        if isinstance(statement, exp.Alter):
            if statement.kind in {"DATABASE", "SCHEMA"}:
                # Database charset/collation settings have no SQLite equivalent.
                continue
            if statement.kind != "TABLE":
                raise SqlDumpImportError("Only table-level ALTER statements are supported in dumps.")
            alters.append(statement)
            continue
        if isinstance(statement, exp.Insert):
            inserts.append(statement)
            continue
        raise SqlDumpImportError(
            f"This dump contains an unsupported {_statement_category(statement)}. "
            "The importer accepts table definitions, literal INSERT ... VALUES data, "
            "and common MySQL export wrappers. No uploaded SQL statement is run."
        )

    if not creates:
        raise SqlDumpImportError("No CREATE TABLE statements were found in the SQL dump.")
    return creates, alters, inserts


def _attach_constraints(
    creates: dict[str, tuple[str, exp.Create]], alters: list[exp.Alter]
) -> None:
    for alter in alters:
        table = _table_from(alter.this)
        key = _table_key(table.name)
        target = creates.get(key)
        if target is None:
            raise SqlDumpImportError("An ALTER TABLE statement refers to a table not in this dump.")
        create = target[1]
        for action in alter.actions:
            if isinstance(action, exp.AutoIncrementProperty):
                # Imported tables are queried read-only; sequence counters aren't needed.
                continue
            if isinstance(action, exp.ModifyColumn):
                # The data-bearing columns are already defined in CREATE TABLE;
                # these common phpMyAdmin changes mainly set AUTO_INCREMENT.
                continue
            if not isinstance(action, exp.AddConstraint):
                raise SqlDumpImportError(
                    "This dump contains an ALTER TABLE change that can't be safely imported."
                )
            for constraint in action.expressions:
                kinds = _constraint_kind(constraint)
                if exp.ForeignKey in kinds or exp.PrimaryKey in kinds:
                    _unqualify_tables(constraint)
                    create.this.append("expressions", constraint.copy())
                elif exp.IndexColumnConstraint in kinds or exp.UniqueColumnConstraint in kinds:
                    # Indexes and uniqueness checks don't change returned row data.
                    continue
                else:
                    raise SqlDumpImportError(
                        "This dump has a table constraint this local importer doesn't support."
                    )


def _insert_target(insert: exp.Insert) -> tuple[str, list[str] | None]:
    target = insert.this
    columns = None
    if isinstance(target, exp.Schema):
        columns = []
        for column in target.expressions:
            if not isinstance(column, exp.Identifier):
                raise SqlDumpImportError("An INSERT statement has an invalid column list.")
            columns.append(column.name)
        target = target.this
    table = _table_from(target)
    return table.name, columns


def _insert_rows(
    connection: sqlite3.Connection,
    insert: exp.Insert,
    table_names: dict[str, str],
) -> int:
    if insert.args.get("conflict") or insert.args.get("ignore") or insert.args.get("returning"):
        raise SqlDumpImportError(
            "Only plain INSERT ... VALUES statements are supported; re-export without "
            "duplicate-key or returning clauses."
        )
    values = insert.expression
    if not isinstance(values, exp.Values):
        raise SqlDumpImportError("The dump must store rows with INSERT ... VALUES statements.")

    table_name, requested_columns = _insert_target(insert)
    actual_table = table_names.get(table_name.casefold())
    if actual_table is None:
        raise SqlDumpImportError("An INSERT statement refers to a table not defined in the dump.")
    pragma = f"PRAGMA table_info({_identifier_sql(actual_table)})"
    available_columns = [row[1] for row in connection.execute(pragma).fetchall()]
    if requested_columns is None:
        columns = available_columns
    else:
        available = {name.casefold(): name for name in available_columns}
        columns = []
        for column in requested_columns:
            canonical = available.get(column.casefold())
            if canonical is None:
                raise SqlDumpImportError("An INSERT statement names a column not in its table.")
            columns.append(canonical)
        if len({column.casefold() for column in columns}) != len(columns):
            raise SqlDumpImportError("An INSERT statement repeats a column name.")

    if not columns:
        raise SqlDumpImportError("A table in the SQL dump has no importable columns.")
    placeholders = ", ".join("?" for _ in columns)
    quoted_columns = ", ".join(_identifier_sql(column) for column in columns)
    insert_sql = (
        f"INSERT INTO {_identifier_sql(actual_table)} ({quoted_columns}) "
        f"VALUES ({placeholders})"
    )
    rows = values.expressions
    if len(rows) == 0:
        return 0
    prepared_rows = []
    for row in rows:
        if not isinstance(row, exp.Tuple) or len(row.expressions) != len(columns):
            raise SqlDumpImportError("An INSERT row doesn't match its table's column count.")
        prepared_rows.append(tuple(_literal_value(value) for value in row.expressions))
    connection.executemany(insert_sql, prepared_rows)
    return len(prepared_rows)


def import_mysql_dump(contents: bytes, destination: str | Path) -> dict[str, int]:
    """Rebuild allowed MySQL dump structures in a new local SQLite file."""
    statements = _parse_dump(contents)
    creates, alters, inserts = _collect_schema(statements)
    _attach_constraints(creates, alters)
    destination_path = Path(destination)
    row_count = 0
    table_names = {key: name for key, (name, _) in creates.items()}

    try:
        connection = sqlite3.connect(destination_path)
        try:
            connection.execute("BEGIN")
            for name, create in creates.values():
                create_sql = create.sql(dialect="sqlite", unsupported_level=ErrorLevel.RAISE)
                connection.execute(create_sql)
            for insert in inserts:
                row_count += _insert_rows(connection, insert, table_names)
                if row_count > MAX_IMPORTED_ROWS:
                    raise SqlDumpImportError(
                        "The SQL dump has more than 500,000 rows; use a smaller export."
                    )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
    except SqlDumpImportError:
        raise
    except Exception:
        raise SqlDumpImportError(
            "I couldn't convert this MySQL dump to a local SQLite copy. It may use "
            "a table definition or value format that this importer doesn't support."
        ) from None

    return {"tables": len(creates), "rows": row_count}
