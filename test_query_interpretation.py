"""Regression tests for query interpretation, Gemini structured output, and safety checks.

Run with: python -m unittest -v test_query_interpretation
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from conversation import (
    format_conversation_context,
    new_conversation_state,
    process_user_message,
)
import llm_interpreter
from planner import plan_question, resolve_department, validate_read_only_sql
from result_formatter import explain_result, format_sql_response
from user_database import connect_sample_database, execute_read_only_sql


class QueryInterpretationTests(unittest.TestCase):
    def assert_ready(self, question, operation, department=None, limit=None):
        decision = plan_question(question)
        self.assertEqual(decision["status"], "ready", decision.get("message"))
        self.assertEqual(decision["plan"]["operation"], operation)
        self.assertEqual(decision["plan"].get("department"), department)
        if limit is not None:
            self.assertEqual(decision["plan"].get("limit"), limit)
        self.assertIn("SELECT", decision["sql"])
        return decision

    def test_average_sales_is_understood_in_one_turn(self):
        decision = self.assert_ready(
            "show average sales", "average_salary_by_department", "Sales"
        )
        self.assertEqual(decision["summary"], "Average salary in Sales")
        self.assertEqual(decision["parameters"], ["Sales"])

    def test_average_synonyms_and_typos(self):
        for question in (
            "what's the average pay for the sales team?",
            "show me the avrage salery in salse",
            "mean salary of sales staff",
        ):
            with self.subTest(question=question):
                self.assert_ready(question, "average_salary_by_department", "Sales")

    def test_missing_department_is_still_clarified(self):
        decision = plan_question("average salary")
        self.assertEqual(decision["status"], "needs_clarification")
        self.assertEqual(decision["pending"]["kind"], "average_department")

    def test_department_followup_resolves_to_real_value(self):
        state = new_conversation_state()
        self.assertEqual(
            process_user_message(state, "average salary")["status"],
            "needs_clarification",
        )
        decision = process_user_message(state, "sales")
        self.assertEqual(decision["status"], "ready")
        self.assertEqual(decision["plan"]["department"], "Sales")
        self.assertEqual(resolve_department("the sales team"), "Sales")

    def test_other_supported_operations(self):
        self.assert_ready("who earns the most", "top_employees_by_salary", limit=1)
        self.assert_ready("top 3 employees by salary", "top_employees_by_salary", limit=3)
        self.assert_ready(
            "how many people work in sales", "employee_count_in_department", "Sales"
        )
        self.assert_ready("count employees by department", "employee_count_by_department")
        self.assert_ready(
            "list everyone in the IT team", "list_employees_by_department", "IT"
        )

    def test_filter_text_never_changes_the_bound_value(self):
        decision = plan_question("show average sales'; DROP TABLE employees; --")
        self.assertEqual(decision["status"], "ready")
        self.assertEqual(decision["parameters"], ["Sales"])
        self.assertEqual(decision["plan"], {
            "operation": "average_salary_by_department",
            "department": "Sales",
        })


class ReadOnlySafetyTests(unittest.TestCase):
    def test_allows_select_and_cte_queries(self):
        valid_queries = [
            "SELECT id, name FROM employees LIMIT 10",
            "SELECT d.name, AVG(e.salary) FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name;",
            "WITH high_paid AS (SELECT name, salary FROM employees WHERE salary > 85000) SELECT * FROM high_paid",
            "SELECT name FROM employees WHERE name = 'DROP TABLE test'",
        ]
        for query in valid_queries:
            with self.subTest(query=query):
                is_safe, reason = validate_read_only_sql(query, dialect="sqlite")
                self.assertTrue(is_safe, reason)

    def test_blocks_destructive_and_stacked_queries(self):
        unsafe_queries = [
            "",
            "DROP TABLE employees",
            "DELETE FROM employees WHERE id = 1",
            "ALTER TABLE employees ADD COLUMN bonus INTEGER",
            "TRUNCATE TABLE employees",
            "UPDATE employees SET salary = 0",
            "INSERT INTO employees VALUES (99, 'X', 1, 0)",
            "PRAGMA table_info(employees)",
            "SELECT * FROM employees; DROP TABLE employees;",
        ]
        for query in unsafe_queries:
            with self.subTest(query=query):
                is_safe, _ = validate_read_only_sql(query, dialect="sqlite")
                self.assertFalse(is_safe)

    def test_execute_read_only_sql_runs_select_and_blocks_drop(self):
        session = connect_sample_database()
        try:
            ok_result = execute_read_only_sql(
                session, "SELECT name, salary FROM employees ORDER BY salary DESC", row_limit=2
            )
            self.assertEqual(ok_result["status"], "ok")
            self.assertEqual(ok_result["row_count"], 2)
            self.assertTrue(ok_result["truncated"])

            blocked = execute_read_only_sql(session, "DROP TABLE employees")
            self.assertEqual(blocked["status"], "error")
            self.assertTrue(blocked["blocked"])
        finally:
            session.close()


class GeminiInterpreterTests(unittest.TestCase):
    def _mock_client(self, response_text: str):
        mock_response = SimpleNamespace(text=response_text, parsed=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        return mock_client

    def test_provider_info_treats_placeholder_key_as_unconfigured(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "your_api_key_here", "GEMINI_MODEL": "gemini-3.5-flash"},
            clear=False,
        ):
            info = llm_interpreter.model_provider_info()
            self.assertEqual(info["provider"], "gemini")
            self.assertEqual(info["model"], "gemini-3.5-flash")
            self.assertFalse(info["configured"])

    def test_classify_and_generate_sql_uses_structured_gemini_config(self):
        payload = {
            "intent": "sql_query",
            "needs_clarification": False,
            "clarification_question": "",
            "sql_query": "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 5",
            "explanation": "Lists the top 5 highest-paid employees.",
        }
        mock_client = self._mock_client(json.dumps(payload))
        schema = '{"tables": [{"table": "employees", "columns": ["id", "name", "salary"]}]}'

        with (
            patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "test-key-123", "GEMINI_MODEL": "gemini-3.5-flash"},
                clear=False,
            ),
            patch.object(llm_interpreter.genai, "Client", return_value=mock_client) as client_ctor,
        ):
            result = llm_interpreter.classify_and_generate_sql(
                "top 5 employees",
                schema,
                dialect="sqlite",
            )

        client_ctor.assert_called_once_with(api_key="test-key-123")
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash")
        config = call_kwargs["config"]
        self.assertEqual(config.temperature, 0.1)
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertIs(config.response_schema, llm_interpreter.ClassificationSQLResponse)
        self.assertIn("employees", config.system_instruction)
        self.assertEqual(result, payload)

    def test_clarification_and_out_of_scope_responses(self):
        clarify_payload = {
            "intent": "clarification_needed",
            "needs_clarification": True,
            "clarification_question": "Which department do you want to filter by?",
            "sql_query": "",
            "explanation": "The request does not specify a department.",
        }
        mock_client = self._mock_client(json.dumps(clarify_payload))
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False),
            patch.object(llm_interpreter.genai, "Client", return_value=mock_client),
        ):
            result = llm_interpreter.classify_and_generate_sql(
                "show average salary", '{"tables": []}'
            )
        self.assertEqual(result["intent"], "clarification_needed")
        self.assertTrue(result["needs_clarification"])
        self.assertIn("department", result["clarification_question"].casefold())

    def test_error_handling_for_missing_key_rate_limit_empty_and_malformed_json(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(llm_interpreter.LLMConfigurationError):
                llm_interpreter.classify_and_generate_sql("hi", "{}")

        rate_limit_client = MagicMock()
        rate_limit_err = Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
        rate_limit_err.code = 429  # type: ignore[attr-defined]
        rate_limit_client.models.generate_content.side_effect = rate_limit_err
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False),
            patch.object(llm_interpreter.genai, "Client", return_value=rate_limit_client),
        ):
            with self.assertRaises(llm_interpreter.LLMRateLimitError):
                llm_interpreter.classify_and_generate_sql("hi", "{}")

        empty_client = self._mock_client("   ")
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False),
            patch.object(llm_interpreter.genai, "Client", return_value=empty_client),
        ):
            with self.assertRaises(llm_interpreter.LLMResponseError):
                llm_interpreter.classify_and_generate_sql("hi", "{}")

        bad_json_client = self._mock_client("{not valid json")
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False),
            patch.object(llm_interpreter.genai, "Client", return_value=bad_json_client),
        ):
            with self.assertRaises(llm_interpreter.LLMResponseError):
                llm_interpreter.classify_and_generate_sql("hi", "{}")

    def test_self_correction_sends_failed_sql_and_error(self):
        fixed_payload = {
            "intent": "sql_query",
            "needs_clarification": False,
            "clarification_question": "",
            "sql_query": "SELECT salary FROM employees LIMIT 5",
            "explanation": "Corrected the column name from pay to salary.",
        }
        mock_client = self._mock_client(json.dumps(fixed_payload))
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False),
            patch.object(llm_interpreter.genai, "Client", return_value=mock_client),
        ):
            result = llm_interpreter.correct_sql_query(
                question="show pay",
                failed_sql="SELECT pay FROM employees",
                error_message="no such column: pay",
                schema_context='{"tables": [{"table": "employees", "columns": ["salary"]}]}',
            )
        prompt_sent = mock_client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("SELECT pay FROM employees", prompt_sent)
        self.assertIn("no such column: pay", prompt_sent)
        self.assertEqual(result["sql_query"], "SELECT salary FROM employees LIMIT 5")

    def test_conversation_context_preserved_for_llm_clarification_followup(self):
        state = new_conversation_state()
        with patch(
            "llm_interpreter.interpret_question",
            return_value={
                "intent": "average_salary",
                "department": None,
                "metric": "salary",
                "limit": None,
                "needs_clarification": True,
            },
        ) as mock_interp:
            # First turn uses a paraphrase that deterministic rules miss -> calls Gemini fallback
            first = process_user_message(state, "give me the payroll benchmark please", use_llm=True)
            self.assertEqual(first["status"], "needs_clarification")
            mock_interp.assert_called_once()
            context = format_conversation_context(state)
            self.assertIn("give me the payroll benchmark please", context)
            # Second turn resolves department from follow-up reply using pending state
            second = process_user_message(state, "Sales", use_llm=True)
            self.assertEqual(second["status"], "ready")
            self.assertEqual(second["plan"]["department"], "Sales")

    def test_generic_clarification_passes_context_to_llm(self):
        state = new_conversation_state()
        state["pending"] = {
            "kind": "generic",
            "original_question": "give me the payroll benchmark",
            "clarification_question": "Which department should I use?",
        }
        with patch(
            "llm_interpreter.interpret_question",
            return_value={
                "intent": "average_salary",
                "department": "IT",
                "metric": "salary",
                "limit": None,
                "needs_clarification": False,
            },
        ) as mock_interp:
            decision = process_user_message(state, "the engineering group", use_llm=True)
            self.assertEqual(decision["status"], "ready")
            self.assertEqual(decision["plan"]["department"], "IT")
            kwargs = mock_interp.call_args.kwargs
            self.assertIn("give me the payroll benchmark", kwargs["conversation_context"])
            self.assertIn("Which department should I use?", kwargs["conversation_context"])

    def test_result_formatter_includes_explanation_and_sql(self):
        result = {"status": "ok", "rows": [{"name": "Ana"}], "row_count": 1, "truncated": False}
        explanation = explain_result(
            {"operation": "generated_sql", "explanation": "Lists matching employees."},
            result,
        )
        self.assertIn("Lists matching employees.", explanation)
        self.assertIn("1 row", explanation)
        formatted = format_sql_response(
            "Lists matching employees.",
            "SELECT name FROM employees LIMIT 1",
            result,
        )
        self.assertIn("```sql", formatted)
        self.assertIn("SELECT name FROM employees LIMIT 1", formatted)


class DiversePhrasingRegressionTests(unittest.TestCase):
    def test_lowest_salary_uses_ascending_order(self):
        for question, expected_limit in (
            ("who earns the least", 1),
            ("lowest paid employee", 1),
            ("bottom 2 earners", 2),
            ("smallest salary", 1),
            ("whos poorest", 1),
        ):
            with self.subTest(question=question):
                decision = plan_question(question)
                self.assertEqual(decision["status"], "ready", decision.get("message"))
                self.assertEqual(decision["plan"]["operation"], "lowest_employees_by_salary")
                self.assertEqual(decision["plan"].get("limit"), expected_limit)
                self.assertIn("ASC", decision["sql"])

    def test_pronoun_it_does_not_match_it_department(self):
        decision = plan_question("count it please")
        self.assertNotEqual(decision.get("plan", {}).get("department"), "IT")
        for trap in ("list it", "show it to me"):
            with self.subTest(trap=trap):
                res = plan_question(trap)
                self.assertNotEqual(res.get("plan", {}).get("department"), "IT")

    def test_dotted_it_and_explicit_it_still_match(self):
        for question in ("how many workers in i.t.", "avg sal in IT", "no of employees in IT"):
            with self.subTest(question=question):
                decision = plan_question(question)
                self.assertEqual(decision["status"], "ready", decision.get("message"))
                self.assertEqual(decision["plan"]["department"], "IT")

    def test_paraphrases_abbreviations_and_typos(self):
        cases = [
            ("tell me avrg salery in salse", "average_salary_by_department", "Sales", None),
            ("sales avg pay", "average_salary_by_department", "Sales", None),
            ("biggest salary", "top_employees_by_salary", None, 1),
            ("top 3 earners", "top_employees_by_salary", None, 3),
            ("top 2 salaries", "top_employees_by_salary", None, 2),
            ("who makes the most money", "top_employees_by_salary", None, 1),
            ("whos richest", "top_employees_by_salary", None, 1),
            ("num of staff in sales", "employee_count_in_department", "Sales", None),
            ("size of sales team", "employee_count_in_department", "Sales", None),
            ("total employees in IT", "employee_count_in_department", "IT", None),
            ("how many in each dept", "employee_count_by_department", None, None),
            ("employees per dept", "employee_count_by_department", None, None),
            ("department wise employee count", "employee_count_by_department", None, None),
            ("all sales employees", "list_employees_by_department", "Sales", None),
            ("sales team members", "list_employees_by_department", "Sales", None),
        ]
        for question, op, dept, limit in cases:
            with self.subTest(question=question):
                decision = plan_question(question)
                self.assertEqual(decision["status"], "ready", decision.get("message"))
                self.assertEqual(decision["plan"]["operation"], op)
                self.assertEqual(decision["plan"].get("department"), dept)
                if limit is not None:
                    self.assertEqual(decision["plan"].get("limit"), limit)

    def test_unknown_department_and_destructive_requests_give_clear_messages(self):
        marketing = plan_question("show average salary in marketing")
        self.assertEqual(marketing["status"], "unsupported")
        self.assertIn("marketing", marketing["message"].casefold())
        self.assertIn("IT", marketing["message"])

        hr = plan_question("how many people work in HR")
        self.assertEqual(hr["status"], "unsupported")
        self.assertIn("hr", hr["message"].casefold())

        for destructive in (
            "drop table employees",
            "delete everyone in sales",
            "update ana salary to 200000",
        ):
            with self.subTest(destructive=destructive):
                res = plan_question(destructive)
                self.assertEqual(res["status"], "unsupported")
                self.assertIn("read-only", res["message"].casefold())

        greeting = plan_question("hello")
        self.assertEqual(greeting["status"], "message")

    def test_followup_accepts_pay_for_top_employees(self):
        state = new_conversation_state()
        self.assertEqual(process_user_message(state, "top employees")["status"], "needs_clarification")
        resolved = process_user_message(state, "pay")
        self.assertEqual(resolved["status"], "ready")
        self.assertEqual(resolved["plan"]["operation"], "top_employees_by_salary")

    def test_sql_safety_blocks_outfile(self):
        ok, _ = validate_read_only_sql(
            'SELECT * FROM employees INTO OUTFILE "/tmp/x"', dialect="mysql"
        )
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
