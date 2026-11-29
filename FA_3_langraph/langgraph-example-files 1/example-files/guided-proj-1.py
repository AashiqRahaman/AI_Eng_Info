# hr_grievance_langgraph.py

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.tools import tool
from langchain_aws import ChatBedrockConverse

from typing import TypedDict, Optional


# -------------------------------------------------------------------
# LLM SETUP
# -------------------------------------------------------------------
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
groq_base_model = os.getenv("GROQ_BASE_URL")
gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_base_url = os.getenv("GEMINI_BASE_URL")
gemini_embedding_model =  "models/gemini-embedding-001"

def get_llm():
    # Active LLM: AWS Bedrock Cohere Command R+
    return ChatOpenAI(model="openai/gpt-oss-120b",
                      api_key=groq_api_key,
                      base_url=groq_base_model)
    
llm = get_llm()


# -------------------------------------------------------------------
# STATE DEFINITION
# -------------------------------------------------------------------
class State(TypedDict):
    grievance_data: dict
    issue_type: str
    tool_result: dict
    tool_used: str
    confidence: float
    human_feedback: Optional[str]
    resolution_summary: str


# -------------------------------------------------------------------
# TOOLS
# -------------------------------------------------------------------
@tool
def salary_dispute_tool(basic_pay: float, months_overdue: int):
    """Compute overdue salary eligibility and amount due."""
    eligible = months_overdue > 0
    amount_due = basic_pay * months_overdue if eligible else 0
    return {"eligible": eligible, "amount_due": amount_due, "months_overdue": months_overdue}


@tool
def leave_denial_tool(leave_balance: int, days_requested: int):
    """Check leave approval based on available balance."""
    approved = leave_balance >= days_requested
    approved_days = days_requested if approved else leave_balance
    shortfall_days = max(0, days_requested - leave_balance)
    return {"approved": approved, "approved_days": approved_days, "shortfall_days": shortfall_days}


@tool
def policy_violation_tool(violation_type: str, severity_score: int):
    """Determine required HR action for a policy violation."""
    if severity_score >= 8:
        action_type = "Termination"
    elif severity_score >= 5:
        action_type = "Warning Letter"
    else:
        action_type = "Counseling Session"
    return {"action_required": True, "action_type": action_type, "violation_type": violation_type}


tools = [salary_dispute_tool, leave_denial_tool, policy_violation_tool]
tools_by_name = {t.name: t for t in tools}

# bind tools to LLM
def get_llm_with_tools(llm, tools):
    return llm.bind_tools(tools)

llm_with_tools = get_llm_with_tools(llm, tools)


# -------------------------------------------------------------------
# AGENTS (NODES)
# -------------------------------------------------------------------
def classify_issue(state: State):
    response = llm.invoke(f"""
    Classify this HR employee grievance into exactly one of:
    [Salary_Dispute, Leave_Denial, Policy_Violation]

    - Salary_Dispute : Employee reports unpaid or incorrectly calculated salary.
    - Leave_Denial   : Employee's leave request was denied or insufficient leave balance.
    - Policy_Violation: Workplace misconduct or company policy breach reported.

    Return ONLY one value: "Salary_Dispute", "Leave_Denial", or "Policy_Violation".
    No extra text.

    Grievance Data: {state['grievance_data']}
    """)
    issue = response.content.strip()
    print(f"ClassifierAgent --> Issue Type: {issue}")
    return {"issue_type": issue}


def decide_and_invoke_tool(state: State):
    response = llm_with_tools.invoke(f"""
    Invoke exactly ONE tool based on the issue type:
    - If issue_type == "Salary_Dispute"    → invoke salary_dispute_tool
    - If issue_type == "Leave_Denial"      → invoke leave_denial_tool
    - If issue_type == "Policy_Violation"  → invoke policy_violation_tool

    issue_type    : {state['issue_type']}
    grievance_data: {state['grievance_data']}
    """)

    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        print(f"ResolverAgent --> Invokes {tool_name}")
        tool_output = tools_by_name[tool_name].invoke(tool_call["args"])
        print(f"Result: {tool_output}")
        return {"tool_used": tool_name, "tool_result": tool_output}


def verify_confidence(state: State):
    prompt = f"""
    Assign a confidence score (0.0 to 1.0) for how well the tool output resolves the issue.
    - High (0.8–1.0) : Tool result clearly and positively resolves the grievance.
    - Medium (0.6–0.79): Partial or borderline resolution.
    - Low (0.0–0.59)  : Tool result is negative, conflicting, or does not resolve the issue.
    Prefer below 0.7 when: salary is not due, leave is denied, or violation requires severe action.

    Return ONLY a single numeric value. No extra text.
    Issue Type: {state['issue_type']}
    Tool Output: {state['tool_result']}
    """
    response = llm.invoke(prompt)
    conf = float(response.content.strip())
    res= max(0.0, min(1.0, float(conf)))
    print(f"VerifierAgent --> Confidence: {res}")
    return {"confidence": res}


def human_review(state: State):
    value = interrupt({
        "grievance_data": state["grievance_data"],
        "tool_output": state["tool_result"],
        "confidence": state["confidence"]
    })
    print(f"Human Feedback: {value}")
    return {"human_feedback": value}


def generate_resolution_summary(state: State):
    response = llm.invoke(f"""
    Write a professional HR resolution response for the employee grievance.

    Issue Type      : {state['issue_type']}
    Tool Result     : {state['tool_result']}
    Confidence Score: {state['confidence']}
    Human Comment   : {state.get('human_feedback', '')}

    Format EXACTLY:
    Issue Type:
    Tool Output:
    Confidence:
    Human Feedback: "Not Required" if empty, otherwise show the comment.
    Resolution Summary: two-line professional, employee-facing conclusion and next steps.
    """)
    print("SummarizerAgent --> Resolution Summary Generated")
    print(response.content)
    return {"resolution_summary": response.content}

def needs_human(state: State):
    return "human_review" if state["confidence"] < 0.7 else "generate_resolution_summary"
# -------------------------------------------------------------------
# GRAPH BUILDER
# -------------------------------------------------------------------
def build_graph():
    workflow = StateGraph(State)

    workflow.add_node("classify_issue", classify_issue)
    workflow.add_node("decide_and_invoke_tool", decide_and_invoke_tool)
    workflow.add_node("verify_confidence", verify_confidence)
    workflow.add_node("human_review", human_review)
    workflow.add_node("generate_resolution_summary", generate_resolution_summary)

    workflow.add_edge(START, "classify_issue")
    workflow.add_edge("classify_issue", "decide_and_invoke_tool")
    workflow.add_edge("decide_and_invoke_tool", "verify_confidence")

    

    workflow.add_conditional_edges(
        "verify_confidence",
        needs_human,
        {
            "human_review": "human_review",
            "generate_resolution_summary": "generate_resolution_summary"
        }
    )
    workflow.add_edge("human_review", "generate_resolution_summary")
    workflow.add_edge("generate_resolution_summary", END)

    return workflow.compile(checkpointer=InMemorySaver())


# -------------------------------------------------------------------
# GRAPH DISPLAY
# -------------------------------------------------------------------
def display_graph(app):
    print("\n--- Graph Structure (ASCII) ---")
    print(app.get_graph().draw_ascii())


# -------------------------------------------------------------------
# MAIN FUNCTION (TESTING)
# -------------------------------------------------------------------
def run_test(app, grievance_data, thread_id="test_thread"):
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke({"grievance_data": grievance_data}, config=config)
    print("\nInitial Output:\n", result)

    # If an interrupt fired, automatically resume with the provided feedback
    if "__interrupt__" in result:
        print("\n--- Interrupt fired ---")
        print("Interrupt payload:", result["__interrupt__"])
        feedback = input("\nEnter HR reviewer feedback: ")
        result = app.invoke(Command(resume=feedback), config=config)
        print("\nFinal Output:\n", result)

    return result


def main():
    app = build_graph()

    # Display the graph before running any test cases
    display_graph(app)

    # ---------------- TEST CASE 1 ----------------
    print("\n========== TEST CASE 1: Salary Dispute ==========")
    grievance_data = {
        "complaint": "My salary for the last 2 months has not been credited to my account.",
        "basic_pay": 75000,
        "months_overdue": 2,
        "leave_balance": 15,
        "days_requested": 5,
        "violation_type": "None",
        "severity_score": 0
    }

    run_test(app, grievance_data, "hr_test_1")

    # ---------------- TEST CASE 2 ----------------
    print("\n========== TEST CASE 2: Leave Denial (HIL expected) ==========")
    grievance_data_2 = {
        "complaint": "My leave application for 10 days was rejected. I need it for a family emergency.",
        "basic_pay": 60000,
        "months_overdue": 0,
        "leave_balance": 3,
        "days_requested": 10,
        "violation_type": "None",
        "severity_score": 0
    }

    run_test(app, grievance_data_2, "hr_test_2")


if __name__ == "__main__":
    main()