"""Connect a user-selected SQLite, MySQL, or PostgreSQL database."""

import importlib
import uuid

import streamlit as st

from conversation import new_conversation_state
import mysql_dump_connection as mysql_dump_connection_module
import user_database as user_database_module

user_database_module = importlib.reload(user_database_module)
DatabaseSetupError = user_database_module.DatabaseSetupError
connect_sample_database = user_database_module.connect_sample_database
connect_server_database = user_database_module.connect_server_database
connect_sqlite_file = user_database_module.connect_sqlite_file
connect_uploaded_sqlite = user_database_module.connect_uploaded_sqlite
select_schema_tables = user_database_module.select_schema_tables
connect_uploaded_mysql_dump = importlib.reload(
    mysql_dump_connection_module
).connect_uploaded_mysql_dump


def _activate(database) -> None:
    previous = st.session_state.get("active_database")
    if previous is not None and previous is not database:
        previous.close()
    st.session_state.active_database = database
    st.session_state.database_id = uuid.uuid4().hex
    welcome = (
        f"Connected to {database.label}. Ask a question about its tables; "
        "I’ll show a read-only query before it runs."
    )
    connection_note = getattr(database, "connection_note", None)
    if connection_note:
        welcome = f"{connection_note} {welcome}"
    st.session_state.messages = [
        {
            "role": "assistant",
            "kind": "text",
            "text": welcome,
        }
    ]
    st.session_state.conversation = new_conversation_state(database.schema_context)
    st.session_state.custom_pending = None
    st.session_state._clear_connection_passwords = True
    st.rerun()


def _report_connection(action) -> None:
    try:
        database = action()
    except DatabaseSetupError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Connection failed ({type(error).__name__}). Check the details and try again.")
    else:
        _activate(database)


st.title("Database setup")
st.write(
    "Connect a SQLite file or a MySQL/PostgreSQL database. The app reads the "
    "table and column structure so the model can understand your schema."
)

st.info(
    "Privacy: the configured model provider (Groq by default) receives your question and selected schema metadata only when model "
    "interpretation is enabled. Database rows, query results, and connection "
    "passwords are not included in model requests. Queries run on this app's "
    "machine. Uploaded SQLite files and imported MySQL dumps are stored "
    "temporarily there and deleted when you disconnect."
)
st.warning(
    "For MySQL and PostgreSQL, connect with a database account that has SELECT "
    "access only to the tables you want to query. The app rejects write queries "
    "and starts read-only transactions where supported; database permissions are "
    "the final access control."
)

active = st.session_state.get("active_database")
if active:
    with st.container(border=True):
        st.subheader("Current connection")
        st.write(f"**{active.label}** · {active.database_type}")
        available_names = [
            table.get("qualified_name", table["table"])
            for table in active.available_schema.get("tables", [])
        ]
        with st.form("schema_table_selection"):
            selected_names = st.multiselect(
                "Tables available for questions",
                options=available_names,
                default=active.selected_table_names,
                key=f"schema_tables_{st.session_state.database_id}",
                help="Only selected table and column names are sent to the configured model provider when interpretation is enabled.",
            )
            save_selection = st.form_submit_button("Save table selection")
        if save_selection:
            try:
                select_schema_tables(active, selected_names)
            except DatabaseSetupError as error:
                st.error(str(error))
            else:
                st.session_state.conversation = new_conversation_state(active.schema_context)
                if "messages" in st.session_state:
                    del st.session_state.messages
                st.session_state.custom_pending = None
                st.rerun()
        st.caption(
            f"{len(active.selected_table_names)} of {len(available_names)} tables/views "
            "selected. No rows were sampled."
        )
        with st.expander("View schema available to questions"):
            st.json(active.schema)
        if st.button("Disconnect", icon=":material/link_off:"):
            active.close()
            st.session_state.active_database = None
            st.session_state.database_id = uuid.uuid4().hex
            if "messages" in st.session_state:
                del st.session_state.messages
            st.session_state.custom_pending = None
            st.session_state.conversation = new_conversation_state()
            st.session_state._clear_connection_passwords = True
            st.rerun()

with st.container(border=True):
    st.subheader("Choose a database")
    if st.button("Use the sample database", icon=":material/database:"):
        _report_connection(connect_sample_database)

    upload_tab, mysql_tab, postgres_tab = st.tabs(
        ["Upload a file", "MySQL", "PostgreSQL"]
    )

    with upload_tab:
        st.caption(
            "Upload a SQLite database (.db, .sqlite, .sqlite3) or a MySQL/phpMyAdmin "
            "export (.sql). The app detects the file type and prepares it for questions."
        )
        st.caption(
            "MySQL .sql imports need table structure and data. The app accepts common "
            "phpMyAdmin export encodings and imports supported tables into a temporary local copy."
        )
        with st.form("database_file_upload_form"):
            uploaded_file = st.file_uploader(
                "Database file",
                type=["db", "sqlite", "sqlite3", "sql"],
                help=(
                    "SQLite files: up to 100 MB. MySQL .sql exports: up to 50 MB and "
                    "must include table structure and data."
                ),
                max_upload_size=100,
            )
            submitted = st.form_submit_button("Use this database", type="primary")
        if submitted:
            if uploaded_file is None:
                st.error("Choose a database file first.")
            elif uploaded_file.name.casefold().endswith(".sql"):
                st.info(
                    "MySQL dump import supports table definitions, literal row inserts, "
                    "and common primary/foreign-key changes. Views, triggers, routines, "
                    "and some MySQL-specific features aren't imported."
                )
                _report_connection(
                    lambda: connect_uploaded_mysql_dump(
                        uploaded_file.getvalue(), uploaded_file.name
                    )
                )
            else:
                _report_connection(
                    lambda: connect_uploaded_sqlite(
                        uploaded_file.getvalue(), uploaded_file.name
                    )
                )

        with st.expander("Use a SQLite file path on this computer"):
            with st.form("sqlite_path_form"):
                path = st.text_input(
                    "SQLite file path",
                    placeholder=r"C:\data\company.db",
                )
                submitted = st.form_submit_button("Connect SQLite file", type="primary")
            if submitted:
                _report_connection(lambda: connect_sqlite_file(path))

    with mysql_tab:
        st.caption(
            "For XAMPP, start MySQL and use 127.0.0.1 with the port shown in XAMPP "
            "(usually 3306). Use an account that can see and SELECT the tables. Remote "
            "MySQL requires verified TLS; local loopback connections may use no TLS."
        )
        with st.form("mysql_form"):
            host = st.text_input("Host", value="127.0.0.1")
            port = st.number_input("Port", min_value=1, max_value=65535, value=3306)
            database_name = st.text_input("Database name")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password", key="mysql_password")
            ca_file = st.text_input("MySQL CA certificate path (optional)")
            submitted = st.form_submit_button("Connect MySQL", type="primary")
        if submitted:
            _report_connection(
                lambda: connect_server_database(
                    "MySQL", host=host, port=int(port), database=database_name,
                    username=username, password=password, ca_file=ca_file,
                )
            )

    with postgres_tab:
        st.caption("TLS and server identity verification are required. Enter a CA file if your server uses a private certificate.")
        with st.form("postgres_form"):
            host = st.text_input("Host", placeholder="localhost", key="pg_host")
            port = st.number_input("Port", min_value=1, max_value=65535, value=5432, key="pg_port")
            database_name = st.text_input("Database name", key="pg_database")
            username = st.text_input("Username", key="pg_username")
            password = st.text_input("Password", type="password", key="pg_password")
            ca_file = st.text_input("PostgreSQL CA certificate path (optional)", key="pg_ca_file")
            submitted = st.form_submit_button("Connect PostgreSQL", type="primary")
        if submitted:
            _report_connection(
                lambda: connect_server_database(
                    "PostgreSQL", host=host, port=int(port), database=database_name,
                    username=username, password=password, ca_file=ca_file,
                )
            )

st.subheader("How the connection works")
st.markdown(
    "1. The app inspects table names, column names/types, and relationships.\n"
    "2. If you enable model interpretation in the sidebar, the configured provider receives those details and your question.\n"
    "3. The app checks the structured plan, builds a parameterized query, and shows it to you. It runs only after you click **Run read-only query**.\n"
    "4. Query results are shown in this app and are never sent back to the model."
)
