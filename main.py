import asyncio
from typing import TypedDict, Optional
from collections.abc import AsyncGenerator
from dotenv import load_dotenv
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

load_dotenv()

langfuse = get_client()


# ── Agent State ────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    user_query: str
    schema: str
    validation_result: Optional[str]   # "valid" | "invalid"
    validation_reason: Optional[str]
    sql_query: Optional[str]
    error: Optional[str]


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm(callbacks=None):
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=callbacks)


# ── Node 1: Schema Validator ───────────────────────────────────────────────────

async def validate_schema(state: AgentState) -> AgentState:
    """Check whether the user query can be answered from the provided schema."""
    langfuse_handler = CallbackHandler()
    llm = get_llm(callbacks=[langfuse_handler])

    system_prompt = """You are a database schema analyst.
Your job is to determine whether a user's natural-language query can be answered
using ONLY the tables and columns present in the provided schema.

Respond in the following JSON format (no markdown, no code fences):
{
  "result": "valid" | "invalid",
  "reason": "<brief explanation>"
}

Rules:
- "valid"   → every entity, attribute, and relationship the query needs is in the schema.
- "invalid" → at least one required table or column is missing from the schema.
"""

    user_message = f"""Schema:
{state['schema']}

User query:
{state['user_query']}

Is the information needed to answer this query fully available in the schema?"""

    response = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ])

    import json
    try:
        parsed = json.loads(response.content.strip())
        result = parsed.get("result", "invalid")
        reason = parsed.get("reason", "")
    except json.JSONDecodeError:
        result = "invalid"
        reason = f"Could not parse validation response: {response.content}"

    return {
        **state,
        "validation_result": result,
        "validation_reason": reason,
    }


# ── Node 2: SQL Generator ──────────────────────────────────────────────────────

async def generate_sql(state: AgentState) -> AgentState:
    """Convert the validated user query into a standard SQL query."""
    langfuse_handler = CallbackHandler()
    llm = get_llm(callbacks=[langfuse_handler])

    system_prompt = """You are an expert SQL engineer.
Given a database schema and a natural-language request, write a correct and
efficient standard SQL query that fulfils the request.

Rules:
- Output ONLY the raw SQL (no explanation, no markdown, no code fences).
- Use standard ANSI SQL unless the schema implies a specific dialect.
- Use explicit JOIN syntax (not implicit comma joins).
- Qualify column names with table aliases when joining multiple tables.
"""

    user_message = f"""Schema:
{state['schema']}

Request:
{state['user_query']}"""

    response = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ])

    return {
        **state,
        "sql_query": response.content.strip(),
    }


# ── Node 3: Error Reporter ─────────────────────────────────────────────────────

def report_error(state: AgentState) -> AgentState:
    return {
        **state,
        "error": (
            f"Schema validation failed: {state.get('validation_reason', 'unknown reason')}. "
            "The query cannot be answered from the provided schema."
        ),
    }


# ── Routing ────────────────────────────────────────────────────────────────────

def route_after_validation(state: AgentState) -> str:
    if state.get("validation_result") == "valid":
        return "generate_sql"
    return "report_error"


# ── Build Graph ────────────────────────────────────────────────────────────────

def build_agent() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("validate_schema", validate_schema)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("report_error", report_error)

    graph.set_entry_point("validate_schema")

    graph.add_conditional_edges(
        "validate_schema",
        route_after_validation,
        {
            "generate_sql": "generate_sql",
            "report_error": "report_error",
        },
    )

    graph.add_edge("generate_sql", END)
    graph.add_edge("report_error", END)

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────────

@observe(name="run_sql_agent", as_type="span")
async def run_sql_agent(user_query: str, schema: str, agent:StateGraph) -> AsyncGenerator[AgentState, None]:
    """Run the SQL deep agent and return the final state."""
    with propagate_attributes(session_id="sql_agent_session") as session:
        async for event in agent.astream({
            "user_query": user_query,
            "schema": schema,
            "validation_result": None,
            "validation_reason": None,
            "sql_query": None,
            "error": None,
        }):
            yield event.get("validate_schema", {}) or event.get("generate_sql") or event.get("report_error") or {}

async def collect_final_result(user_query: str, schema: str) -> AgentState:
    final_state = None
    agent = build_agent()
    async for state in run_sql_agent(user_query, schema, agent):
        if state.get("validation_result", "") == "invalid":
            print("Validation failed:", state.get("validation_reason", "unknown reason"))
            final_state = state
            break
        if state.get("sql_query") or state.get("error"):
            final_state = state
            break
    return final_state

# ── Demo ───────────────────────────────────────────────────────────────────────

EXAMPLE_SCHEMA = """
Table: customers
  - customer_id  INT PRIMARY KEY
  - name         VARCHAR(100)
  - email        VARCHAR(100)
  - country      VARCHAR(50)
  - created_at   TIMESTAMP

Table: orders
  - order_id     INT PRIMARY KEY
  - customer_id  INT REFERENCES customers(customer_id)
  - order_date   DATE
  - total_amount DECIMAL(10,2)
  - status       VARCHAR(20)   -- 'pending' | 'shipped' | 'delivered' | 'cancelled'

Table: order_items
  - item_id      INT PRIMARY KEY
  - order_id     INT REFERENCES orders(order_id)
  - product_id   INT
  - quantity     INT
  - unit_price   DECIMAL(10,2)

Table: products
  - product_id   INT PRIMARY KEY
  - name         VARCHAR(100)
  - category     VARCHAR(50)
  - price        DECIMAL(10,2)
"""

if __name__ == "__main__":
    if not langfuse.auth_check():
        print("Warning: Langfuse authentication failed. Traces will not be saved.")

    # ── Test 1: valid query ────────────────────────────────────────────────────
    print("=" * 60)
    print("TEST 1 — Valid query")
    print("=" * 60)
    result = asyncio.run(collect_final_result(
        user_query=(
            "Show me all customers in USA who have placed an order in the last month, along with their order details."
        ),
        schema=EXAMPLE_SCHEMA)
    )
    if result["sql_query"]:
        print("SQL:\n", result["sql_query"])
    else:
        print("Error:", result["error"])

    # ── Test 2: invalid query (missing table) ──────────────────────────────────
    print("\n" + "=" * 60)
    print("TEST 2 — Invalid query (missing table)")
    print("=" * 60)
    result = asyncio.run(collect_final_result(
        user_query="List all suppliers and their contact details.",
        schema=EXAMPLE_SCHEMA,
        )
    )
    if result["sql_query"]:
        print("SQL:\n", result["sql_query"])
    else:
        print("Error:", result["error"])
