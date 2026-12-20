"""Plain-language summaries grounded only in the executed result."""

from typing import Any, Dict


def explain_result(plan: Dict[str, Any], result: Dict[str, Any]) -> str:
    if result.get("status") == "error":
        return result.get("safe_error") or "The query could not be completed safely."

    operation = plan.get("operation")
    rows = result.get("rows", [])
    count = result.get("row_count", 0)

    if result.get("status") == "empty":
        if operation == "average_salary_by_department":
            return "No salary values were returned for that department."
        return "No rows matched this query."

    if operation == "average_salary_by_department":
        value = rows[0].get("average_salary") if rows else None
        if value is None:
            return "No salary values were available to average."
        explanation = (
            f"The average salary in {plan['department']} is {value:,.2f}, "
            "based on the matching employee rows."
        )
    elif operation == "top_employees_by_salary":
        noun = "employee" if count == 1 else "employees"
        explanation = f"Found {count} {noun}, ordered by salary from highest to lowest."
    elif operation == "lowest_employees_by_salary":
        noun = "employee" if count == 1 else "employees"
        explanation = f"Found {count} {noun}, ordered by salary from lowest to highest."
    elif operation == "list_employees_by_department":
        noun = "employee" if count == 1 else "employees"
        explanation = f"Found {count} {noun} in {plan['department']}."
    elif operation == "employee_count_in_department":
        total = rows[0].get("employee_count", 0) if rows else 0
        explanation = f"{plan['department']} has {total} employees in this sample."
    elif operation == "employee_count_by_department":
        explanation = f"Returned employee counts for {count} departments."
    elif operation in {"custom_query", "generated_sql"}:
        noun = "row" if count == 1 else "rows"
        summary = (plan.get("explanation") or plan.get("summary") or "").strip()
        if summary:
            explanation = f"{summary} ({count} {noun} returned.)"
        else:
            explanation = f"Returned {count} {noun}."
    else:
        noun = "row" if count == 1 else "rows"
        explanation = f"Returned {count} {noun}."

    if result.get("truncated"):
        limit = result.get("limit")
        explanation += (
            f" The display reached its {limit}-row limit; additional matching rows "
            "may exist."
        )
    return explanation


def format_sql_response(
    explanation: str,
    sql_query: str,
    result: Dict[str, Any] | None = None,
) -> str:
    """Format a clean natural-language summary alongside the SQL query."""
    parts = []
    if explanation and explanation.strip():
        parts.append(explanation.strip())
    if result is not None:
        status = result.get("status")
        if status == "error":
            parts.append(result.get("safe_error") or "The query could not be completed safely.")
        elif status == "empty":
            parts.append("No rows matched this query.")
        else:
            count = result.get("row_count", 0)
            noun = "row" if count == 1 else "rows"
            summary = f"Returned {count} {noun}."
            if result.get("truncated"):
                summary += f" Showing the first {result.get('limit')} rows."
            parts.append(summary)
    if sql_query and sql_query.strip():
        parts.append(f"SQL:\n```sql\n{sql_query.strip()}\n```")
    return "\n\n".join(parts)
