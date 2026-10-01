"""Connect an uploaded MySQL dump through a temporary local SQLite copy."""

from pathlib import Path
import importlib
import sys
import tempfile

from user_database import DatabaseSetupError, connect_sqlite_file


def connect_uploaded_mysql_dump(contents: bytes, filename: str):
    """Import a supported dump; keep optional parsing dependencies lazy."""
    try:
        if "sql_dump_import" in sys.modules:
            importer = importlib.reload(sys.modules["sql_dump_import"])
        else:
            importer = importlib.import_module("sql_dump_import")
        max_sql_dump_bytes = importer.MAX_SQL_DUMP_BYTES
        dump_import_error = importer.SqlDumpImportError
        import_mysql_dump = importer.import_mysql_dump
    except ModuleNotFoundError as error:
        if error.name == "sqlglot":
            raise DatabaseSetupError(
                "MySQL .sql import needs the project's SQLGlot package. Start the app "
                "with the project's .venv, or install the requirements in the Python "
                "environment running Streamlit."
            ) from None
        raise

    if not contents:
        raise DatabaseSetupError("Choose a non-empty MySQL .sql dump first.")
    if len(contents) > max_sql_dump_bytes:
        raise DatabaseSetupError("MySQL SQL dump uploads are limited to 50 MB.")
    if Path(filename).suffix.casefold() != ".sql":
        raise DatabaseSetupError("Upload a .sql file exported from MySQL or phpMyAdmin.")

    temporary_directory = tempfile.TemporaryDirectory(prefix="text2sql_mysql_dump_")
    temporary_path = str(Path(temporary_directory.name) / "imported_dump.db")
    try:
        import_summary = import_mysql_dump(contents, temporary_path)
        display_name = Path(filename).name or "MySQL SQL dump"
        session = connect_sqlite_file(
            temporary_path,
            label=f"{display_name} (temporary local copy)",
        )
        session.database_type = "Imported MySQL dump · temporary SQLite"
        session.temporary_path = temporary_path
        session.temporary_directory = temporary_directory
        session.connection_note = (
            f"Imported {import_summary['tables']} tables and {import_summary['rows']} rows "
            "into a temporary local copy."
        )
        return session
    except dump_import_error as error:
        temporary_directory.cleanup()
        raise DatabaseSetupError(str(error)) from None
    except Exception:
        temporary_directory.cleanup()
        raise
