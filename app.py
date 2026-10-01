"""Main Streamlit entry point and shared user-session settings."""

import uuid

import streamlit as st

from conversation import new_conversation_state
from llm_interpreter import model_provider_info
from user_database import DatabaseSetupError, connect_sample_database


st.set_page_config(
    page_title="Ask your data",
    page_icon="🗃️",
    layout="wide",
)


def _initialize_session() -> None:
    if st.session_state.pop("_clear_connection_passwords", False):
        for key in ("mysql_password", "pg_password"):
            if key in st.session_state:
                st.session_state[key] = ""
    if "active_database" not in st.session_state:
        try:
            st.session_state.active_database = connect_sample_database()
        except DatabaseSetupError as error:
            st.error(f"The sample database could not open: {error}")
            st.stop()
        st.session_state.database_id = uuid.uuid4().hex
    st.session_state.setdefault("database_id", uuid.uuid4().hex)
    st.session_state.setdefault(
        "messages",
        [
            {
                "role": "assistant",
                "kind": "text",
                "text": "Ask a question about the connected database. I’ll show you the read-only query before it runs.",
            }
        ],
    )
    if "conversation" not in st.session_state:
        st.session_state.conversation = new_conversation_state(
            st.session_state.active_database.schema_context
            if st.session_state.active_database
            else None
        )
    st.session_state.setdefault("default_row_limit", 10)
    st.session_state.setdefault("custom_pending", None)


_initialize_session()

with st.sidebar:
    st.subheader("Connection")
    active = st.session_state.active_database
    if active:
        st.write(active.label)
        st.caption(active.database_type)
    else:
        st.caption("No database connected")

    st.markdown("**Privacy**")
    model_info = model_provider_info()
    has_api_key = model_info["configured"]
    st.session_state.setdefault("allow_cloud_model", False)
    if not has_api_key:
        st.session_state.allow_cloud_model = False
    st.checkbox(
        "Allow model interpretation",
        key="allow_cloud_model",
        disabled=not has_api_key,
        help=(
            "When enabled, the configured provider receives your question and selected schema metadata. "
            "OpenRouter may route the request to one of its model providers. Database rows, results, "
            "and credentials are never included."
        ),
    )
    if has_api_key:
        st.caption(f"Provider: {model_info['provider']} · Model: {model_info['model']}")
        if st.session_state.allow_cloud_model:
            st.caption(
                "The provider receives your question and selected schema only. OpenRouter may route them to a model provider; database rows and query results stay in this app."
            )
        else:
            st.caption(
                "Model interpretation is off. Turn on the checkbox above to use the provider; only your question and selected schema will be sent."
            )
    elif model_info["configuration_error"]:
        st.caption("TEXT2SQL_PROVIDER must be set to auto, openrouter, or groq.")
    else:
        st.caption("Set OPENROUTER_API_KEY or GROQ_API_KEY in the app environment to enable model interpretation.")

    st.number_input(
        "Default row limit",
        min_value=1,
        max_value=50,
        step=1,
        key="default_row_limit",
        help="The app never displays more than 50 rows for one question.",
    )

    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "kind": "text",
                "text": "Ask a question about the connected database. I’ll show you the read-only query before it runs.",
            }
        ]
        st.session_state.custom_pending = None
        schema_context = active.schema_context if active else None
        st.session_state.conversation = new_conversation_state(schema_context)
        st.rerun()

page = st.navigation(
    [
        st.Page("app_pages/ask.py", title="Ask your data", icon=":material/chat:"),
        st.Page(
            "app_pages/database_setup.py",
            title="Database setup",
            icon=":material/storage:",
        ),
    ],
    position="sidebar",
)
page.run()
