# leave_request_processor.py
# ---------------------------------------------------------------
# Simple Linear LangGraph Workflow — Employee Leave Request Processor
#
# Scenario:
#   An employee submits a leave request with details like leave type,
#   days requested, and leave balance. The system:
#     1. Uses an LLM to classify the leave type from the request text.
#     2. Invokes a tool to compute eligibility and remaining balance.
#     3. Uses an LLM to generate a professional approval/rejection letter.
#
# Workflow:
#   START → classify_leave → check_and_compute → generate_response → END
#
# No conditional edges. No Human-in-the-Loop. Pure linear pipeline.
# ---------------------------------------------------------------

from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langchain_aws import ChatBedrockConverse
from typing import TypedDict


# -------------------------------------------------------------------
# LLM SETUP
# -------------------------------------------------------------------
def get_llm():
    return ChatBedrockConverse(
        model="cohere.command-r-plus-v1:0",
        max_tokens=512,
        region_name="us-east-1"
    )

llm = get_llm()


# -------------------------------------------------------------------
# STATE DEFINITION
# -------------------------------------------------------------------
class State(TypedDict):
    request_data: dict          # Raw leave request submitted by the employee
    leave_type: str             # LLM-classified type: Sick, Casual, or Earned
    tool_result: dict           # Output from the eligibility tool
    response_letter: str        # Final employee-facing response


# -------------------------------------------------------------------
# TOOL
# -------------------------------------------------------------------
@tool
def leave_eligibility_tool(leave_balance: int, days_requested: int):
    """Check whether the employee has enough leave balance and compute the result."""
    approved = leave_balance >= days_requested
    approved_days = days_requested if approved else leave_balance
    remaining_balance = max(0, leave_balance - approved_days)
    shortfall = max(0, days_requested - leave_balance)
    return {
        "approved": approved,
        "approved_days": approved_days,
        "remaining_balance": remaining_balance,
        "shortfall": shortfall
    }


tools = [leave_eligibility_tool]
tools_by_name = {t.name: t for t in tools}

# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)


# -------------------------------------------------------------------
# NODES
# -------------------------------------------------------------------

# Node 1 — ClassifierAgent: LLM classifies the leave type
def classify_leave(state: State):
    response = llm.invoke(f"""
    Classify this employee leave request into exactly one of:
    [Sick, Casual, Earned]

    - Sick   : Medical reasons, illness, hospitalization, doctor visits.
    - Casual : Personal errands, short personal leave, family events.
    - Earned : Planned vacation, long holidays, travel.

    Return ONLY one word: "Sick", "Casual", or "Earned".
    No extra text.

    Leave Request: {state['request_data']}
    """)
    leave_type = response.content.strip()
    print(f"  ClassifierAgent  --> Leave Type: {leave_type}")
    return {"leave_type": leave_type}


# Node 2 — ResolverAgent: LLM selects and invokes the tool
def check_and_compute(state: State):
    response = llm_with_tools.invoke(f"""
    You have one tool: leave_eligibility_tool.
    Invoke it using the leave_balance and days_requested from the data below.

    Leave Request Data: {state['request_data']}
    """)

    if not response.tool_calls:
        return {"tool_result": {}}

    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        tool_output = tools_by_name[tool_name].invoke(tool_call["args"])
        print(f"  ResolverAgent    --> Tool: {tool_name}")
        print(f"                       Result: {tool_output}")
        return {"tool_result": tool_output}


# Node 3 — SummarizerAgent: LLM writes a professional response letter
def generate_response(state: State):
    response = llm.invoke(f"""
    Write a short, professional HR response letter (4-5 lines) for this
    employee leave request.

    Leave Type       : {state['leave_type']}
    Days Requested   : {state['request_data'].get('days_requested')}
    Tool Result      : {state['tool_result']}

    If approved, congratulate and mention remaining balance.
    If rejected or partially approved, explain the shortfall politely
    and suggest the employee speak with their manager.
    """)
    print(f"  SummarizerAgent  --> Response Letter Generated")
    return {"response_letter": response.content}


# -------------------------------------------------------------------
# GRAPH BUILDER
# -------------------------------------------------------------------
def build_graph():
    workflow = StateGraph(State)

    # Add nodes
    workflow.add_node("classify_leave", classify_leave)
    workflow.add_node("check_and_compute", check_and_compute)
    workflow.add_node("generate_response", generate_response)

    # Wire edges — simple linear chain, no conditional edges
    workflow.add_edge(START, "classify_leave")
    workflow.add_edge("classify_leave", "check_and_compute")
    workflow.add_edge("check_and_compute", "generate_response")
    workflow.add_edge("generate_response", END)

    return workflow.compile()


# -------------------------------------------------------------------
# GRAPH DISPLAY
# -------------------------------------------------------------------
def display_graph(app):
    print("\n--- Graph Structure (ASCII) ---")
    print(app.get_graph().draw_ascii())


# -------------------------------------------------------------------
# TEST RUNNER
# -------------------------------------------------------------------
def run_test(app, request_data, test_label="Test"):
    print(f"\n{'='*60}")
    print(f"  {test_label}")
    print(f"{'='*60}")
    print(f"  Input: {request_data}\n")

    result = app.invoke({"request_data": request_data})

    print(f"\n--- Final State ---")
    print(f"  Leave Type       : {result['leave_type']}")
    print(f"  Tool Result      : {result['tool_result']}")
    print(f"  Response Letter  :\n{result['response_letter']}")
    return result


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
def main():
    app = build_graph()
    display_graph(app)

    # ---- TEST CASE 1: Approved (sufficient balance) ----
    request_1 = {
        "employee_name": "Anita Sharma",
        "reason": "I need 3 days off next week for a family wedding.",
        "leave_balance": 12,
        "days_requested": 3
    }
    run_test(app, request_1, "TEST CASE 1 — Casual Leave (Expected: Approved)")

    # ---- TEST CASE 2: Rejected (insufficient balance) ----
    request_2 = {
        "employee_name": "Rahul Mehta",
        "reason": "I have a severe flu and the doctor advised 7 days of rest.",
        "leave_balance": 2,
        "days_requested": 7
    }
    run_test(app, request_2, "TEST CASE 2 — Sick Leave (Expected: Partially Approved)")

    # ---- TEST CASE 3: Approved (exact balance) ----
    request_3 = {
        "employee_name": "Sneha Iyer",
        "reason": "Planning a 5-day vacation to Goa.",
        "leave_balance": 5,
        "days_requested": 5
    }
    run_test(app, request_3, "TEST CASE 3 — Earned Leave (Expected: Approved, 0 remaining)")


if __name__ == "__main__":
    main()
