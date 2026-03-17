# SQL Deep Agent          

## Architecture(LangGraph)                  

user_query + schema
          │
          ▼                                      
    [validate_schema]  ──── invalid ────▶  [report_error]  ──▶  END
          │
        valid
          │
          ▼
   [generate_sql]  ──────────────────────────────────────────▶  END

## Nodes

┌─────────────────┬──────────────────────────────────────────────────────────────┐
│      Node       │      Role                                                    │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ validate_schema │ LLM checks if every entity/column in the request exists in.  |
|                 | the schema. Returns valid/invalid + reason.                  │
├─────────────────┼──────────────────────────────────────────────────────────────┤
| generate_sql    │ LLM generates clean ANSI SQL only if validation passed.      │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ report_error    │ Surfaces a clear error message when the schema is            │
|                 | insufficient.                                                |
└─────────────────┴──────────────────────────────────────────────────────────────┘

## Tracing

Each node attaches a CallbackHandler → every LLM call appears as a span in Langfuse under the sql-deep-agent trace, tagged by step.

## To run

`uv run main.py (or python main.py)`

You can also import run_sql_agent(user_query, schema) directly from your own code.