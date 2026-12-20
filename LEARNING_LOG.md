# Learning log

## Starting point

- Python comfort reported as 4/5.
- MySQL/SQL comfort reported as 3/5.
- The original training database is synthetic SQLite.

## Earlier checkpoints

- `schema.sql` created a sample database with departments and employees.
- The IT sample salaries average 95,000.
- The initial planner handled the average question and asked what “top employees” should mean.

## Current implementation checkpoint

- Added a Database setup page for SQLite file upload/path, MySQL, and PostgreSQL.
- The app inspects table/column types and foreign-key metadata without sampling rows; users can choose which tables/views to expose to questions.
- Custom-schema interpretation is opt-in. Groq receives the question and selected schema metadata only; database rows, query results, and connection credentials stay out of model requests.
- The model returns structured plan fields rather than SQL. Local code validates identifiers and foreign-key joins, binds values, and builds SQLAlchemy `SELECT` expressions; read-only SQLite access and read-only transactions protect execution.
- Fixed confirmation handling for “yes”, preserves retry context after planning exceptions, added a visible retry action, and recognizes explicit top-N ranking counts.
- Updated UI copy and collapsed SQL details by default; the app's UI has no 80/20 learning-path panel.
- The project dependencies are installed in the VS Code project's `.venv`; the sample SQLite schema inspection was verified. MySQL now uses SQLAlchemy's `mysql+mysqlconnector` dialect with MySQL Connector/Python, while PostgreSQL uses psycopg.
- Local loopback MySQL may use a non-TLS connection for XAMPP-style development. Remote MySQL still verifies TLS; connection errors now show sanitized, cause-specific guidance.
- A live MySQL/XAMPP connection has not yet been verified because its connection settings are entered privately in the app.
- Added MySQL Connector/Python and SQLGlot support. MySQL/phpMyAdmin `.sql` uploads are parsed into a temporary read-only SQLite copy; the original script is not executed. The importer handles table definitions, literal row inserts, and common primary-key/foreign-key changes, with clear boundaries for unsupported dump features.
- Combined SQLite and MySQL dump uploads under one file upload option, with automatic type selection and UTF-8/UTF-16/Windows text decoding for SQL exports. Local MySQL setup now defaults to `127.0.0.1` and reports a safe error code/SQLSTATE with XAMPP-specific guidance when schema inspection fails.
- Custom database table/schema/column listings and question examples are answered from inspected metadata without calling Groq. Provider failures now map to safe, actionable guidance without logging the question, schema, credentials, or response body; range wording such as “roll number 1 to 10” is described as an inclusive filter.
- Model responses now use JSON Object Mode, with their format described in the prompt and validated locally by Pydantic before any plan reaches the safe SQL builder. This avoids depending on provider-side strict-schema compatibility while keeping model-generated SQL out of the execution path.
- Simple row-list requests that name one exact table and simple column-list requests can be planned locally, then still go through the schema validator and read-only preview. The configured model ID is visible in the sidebar to help diagnose account/model settings.
- The model client can use Groq or OpenRouter through the same OpenAI-compatible SDK. OpenRouter can be selected with `OPENROUTER_API_KEY`; the default model is its `openrouter/free` router, with local Pydantic validation retained.
- Tightened offline schema-question detection so mentioning a source such as “from the student table” no longer returns schema metadata instead of planning a data query. The UI now states clearly when model interpretation is off; sending question/schema metadata remains an explicit opt-in.
- Made sample interpretation tolerant of paraphrases: it resolves department values written in the question (including “sales team” and mild typos) against the local database, treats “average/mean/avg” as the sample's only numeric measure (salary), and understands “show average sales” in one turn. Clarifications still ask for a genuinely missing department. Follow-up replies use the same department resolver.
- Strengthened the optional model prompts with synonym, value-versus-column, and few-shot guidance for both sample intents and custom-schema plans. Model drafts still cannot contain SQL, and missing fields are backed by local resolution.
- Fixed a latent ranking crash: plan summaries are now formatted only for the chosen operation, so “who earns the most” no longer raises a `KeyError` for a missing department.
- Added `test_query_interpretation.py` (stdlib `unittest`) covering the reported conversation, paraphrases, clarifications, ranking, and bound-value safety.

## Next learning checkpoint

After installing requirements and starting the app, trace one custom-database question through metadata inspection, model drafting, SQL validation, and read-only execution. For the sample flow, compare a question, clarification reply, plan, SQL template, and result rows.
