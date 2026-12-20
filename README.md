# Text-to-SQL clarification engine

A local Streamlit learning project for asking questions about a sample database or a database you connect. The sample path uses fixed, parameterized query templates. Custom-database mode inspects the selected schema, asks an optional model for a structured query plan, builds SQL locally from checked schema identifiers, previews it, and waits for your approval before running it.

## Start on Windows

Use Python 3.10 or newer. Open PowerShell in the project folder:

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python init_db.py
streamlit run app.py
~~~

The bundled sample database works without an API key. Natural-language questions about a custom database need a Groq or OpenRouter API key so the model can interpret the selected schema.

## Connect a database

Open **Database setup** in the app. The **Upload a file** option accepts SQLite database files and MySQL/phpMyAdmin `.sql` exports; the app detects the format. You can also:

- Open a SQLite file by path.
- Connect to MySQL or PostgreSQL by entering its host, database, username, and password.
- Return to the bundled sample database or disconnect the current connection.
- Choose which tables/views are available to questions; this also narrows the schema metadata sent to the configured model provider.

SQLite uploads are limited to 100 MB; SQL dumps are limited to 50 MB. Uploaded files are staged in a temporary directory on the app host and cleaned up when you disconnect. SQL dump import accepts `CREATE TABLE`, literal `INSERT ... VALUES`, and common primary-key/foreign-key changes; it parses and rebuilds those structures locally instead of executing the uploaded script. Stored procedures, triggers, views, and unsupported `ALTER TABLE` features are not imported. Common UTF-8, UTF-16, and Windows/Latin-1 exports are decoded automatically.

Install the project requirements after updating this project. The MySQL connection uses MySQL Connector/Python and the SQLGlot parser handles uploaded MySQL dumps. PostgreSQL uses psycopg. PostgreSQL requires TLS and server identity verification. Remote MySQL connections require TLS certificate and server identity verification; explicit loopback hosts (`localhost`, `127.0.0.1`, or `::1`) can connect without TLS for local development. Both remote connectors accept an optional CA certificate path for private database servers.

Use a read-only database account, with access limited to the tables you want to ask about. The app rejects non-`SELECT` statements, limits query size and output, and opens SQLite files in read-only mode. MySQL and PostgreSQL queries run in read-only transactions. Database permissions are still the final safety boundary; do not connect a broad administrator account.

## Data privacy

- With **Allow model interpretation** turned off, no question or schema is sent to the configured model provider.
- When it is on, the app sends the question and selected schema metadata (table names, column names/types, and relationships) to the configured model service. OpenRouter may route this prompt to one of its model providers. The app does not send table rows, query results, credentials, or database connection details.
- The model returns a structured plan, not SQL. Local Python/SQLAlchemy code checks the tables, columns, joins, operations, and filters, then builds a parameterized `SELECT`. The app sends it to your selected database only after you click **Run read-only query**. Query results are never sent back to the model.
- SQLite uploads are held in a temporary file on the machine running the app and removed when you disconnect. Database connections and passwords stay in the app session and are not saved to project files.
- If you deploy the app on a server, the server becomes the machine that receives uploads, credentials, and query results. Use only a trusted host and read-only database users.

## Configure a model provider

Set the key in the same PowerShell window where you launch Streamlit, then restart the app. The key stays in that terminal session and is not saved in project files.

### OpenRouter

Create a key in the [OpenRouter dashboard](https://openrouter.ai/settings/keys), then set:

~~~powershell
$env:OPENROUTER_API_KEY = "paste-your-key-here"
$env:TEXT2SQL_PROVIDER = "openrouter"
# Optional; this is the default OpenRouter model:
$env:TEXT2SQL_MODEL = "openrouter/free"
streamlit run app.py
~~~

`openrouter/free` routes each request to a currently available free model. You can set `TEXT2SQL_MODEL` to another model slug from the [OpenRouter catalog](https://openrouter.ai/models). Free-model availability and rate limits can vary.

### Groq

Create a key in the [Groq Console](https://console.groq.com/keys), then set:

~~~powershell
$env:GROQ_API_KEY = "paste-your-key-here"
$env:TEXT2SQL_PROVIDER = "groq"
# Optional; this is the default Groq model:
$env:TEXT2SQL_MODEL = "openai/gpt-oss-20b"
streamlit run app.py
~~~

If `TEXT2SQL_PROVIDER` is `auto` or unset, the app chooses OpenRouter when `OPENROUTER_API_KEY` is present, otherwise Groq. You can set `TEXT2SQL_BASE_URL` to override the provider endpoint. The sidebar shows the active provider and model. With either provider, only the question and selected schema metadata are sent; rows and results stay in this app.

## Try the sample questions

- Show average sales (understood as average salary in the Sales department)
- What is the average salary in IT?
- What's the average pay for the sales team?
- Show me the top employees. Reply “yes” to confirm salary ranking.
- Show me the top 2 employees by salary.
- Who earns the most?
- List everyone in the IT team.
- How many people work in Sales?
- Count employees by department.

The sample interpreter also tolerates mild typos and department names written without the word “department”. It still asks which department to use when a question such as “average salary” genuinely leaves one out. You can view the plan in plain language, expand **Show SQL preview** if you want to study the SQL, and click **Run read-only query** to see the result rows.

## Learn the 20% that does most of the work

Trace one question through five concepts: recognize intent, clarify missing information, form a plan, map the plan to SQL, and explain the rows. Predict the SQL before expanding the preview. For the sample path, follow `conversation.py`, `planner.py`, and `database.py`. For a custom connection, follow `llm_interpreter.py`, `user_database.py`, and `app_pages/ask.py`; the model returns plan fields, while SQLAlchemy creates the actual SQL and bind parameters locally.

## Project structure

- `schema.sql` defines the bundled training tables.
- `init_db.py` creates `company.db` from the sample schema.
- `database.py` provides the sample's fixed query templates and read-only execution.
- `planner.py` maps supported sample questions into plans.
- `conversation.py` remembers clarification answers and recoverable questions.
- `llm_interpreter.py` extracts sample intents and custom-schema query plans; it has no SQL output field.
- `user_database.py` connects to user databases, inspects metadata, validates plan identifiers and foreign-key joins, builds SQLAlchemy expressions, and executes bounded read-only queries.
- `mysql_dump_connection.py` prepares an uploaded MySQL dump as a temporary local database.
- `sql_dump_import.py` parses supported MySQL DDL and literal inserts; it never runs the uploaded SQL script directly.
- `app.py` sets up shared app state and navigation.
- `app_pages/ask.py` provides the query chat, preview, retry, and result view.
- `app_pages/database_setup.py` provides the database connection page.
- `test_query_interpretation.py` checks sample-question interpretation with the standard library's `unittest` (run `python -m unittest -v test_query_interpretation`).

## Scope and limitations

Supported connectors are SQLite, MySQL, and PostgreSQL. The model needs an API key for custom-schema questions. It only sees schema metadata, so it can miss business definitions that are not represented in the schema. Review every preview before execution. The sample database is synthetic; custom databases remain on the app host, but the app is still a learning prototype rather than a production access-control system.
