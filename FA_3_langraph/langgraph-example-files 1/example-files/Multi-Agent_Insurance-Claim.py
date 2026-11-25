# insurance_claim_langgraph.py

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.tools import tool
from langchain_aws import ChatBedrockConverse

from typing import TypedDict, Optional


# -------------------------------------------------------------------
# LLM SETUP
# -------------------------------------------------------------------
def get_llm():
    # Active LLM: AWS Bedrock Cohere Command R+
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
    claim_data: dict
    claim_type: str
    tool_result: dict
    tool_used: str
    confidence: float
    adjuster_note: Optional[str]
    decision_letter: str


# -------------------------------------------------------------------
# TOOLS
# -------------------------------------------------------------------
@tool
def auto_accident_tool(damage_estimate: float, coverage_limit: float, deductible: float):
    """Compute payout for an auto accident claim after applying deductible and coverage limit."""
    covered = max(0, damage_estimate - deductible)
    payout = min(covered, coverage_limit)
    if damage_estimate <= deductible:
        status = "Denied"
    elif covered > coverage_limit:
        status = "PartiallyCovered"
    else:
        status = "Approved"
    return {"payout": payout, "status": status, "covered_amount": covered}


@tool
def health_bill_tool(bill_amount: float, deductible_remaining: float, coverage_percent: float):
    """Compute reimbursable amount for a health bill after deductible and coverage percentage."""
    after_deductible = max(0, bill_amount - deductible_remaining)
    reimbursable = round(after_deductible * (coverage_percent / 100), 2)
    if bill_amount <= deductible_remaining:
        status = "DeductibleNotMet"
    elif coverage_percent >= 90:
        status = "FullyCovered"
    else:
        status = "PartiallyCovered"
    return {"reimbursable_amount": reimbursable, "status": status, "after_deductible": after_deductible}


@tool
def property_damage_tool(damage_type: str, damage_amount: float, policy_limit: float):
    """Assess a property damage claim and determine payout and severity category."""
    if damage_amount >= policy_limit:
        category = "Total_Loss"
    elif damage_amount >= 0.5 * policy_limit:
        category = "Major"
    else:
        category = "Minor"
    assessed_payout = min(damage_amount, policy_limit)
    return {"assessed_payout": assessed_payout, "category": category, "damage_type": damage_type}


tools = [auto_accident_tool, health_bill_tool, property_damage_tool]
tools_by_name = {t.name: t for t in tools}

# bind tools to LLM
def get_llm_with_tools(llm, tools):
    return llm.bind_tools(tools)

llm_with_tools = get_llm_with_tools(llm, tools)


# -------------------------------------------------------------------
# AGENTS (NODES)
# -------------------------------------------------------------------
def classify_claim(state: State):
    response = llm.invoke(f"""
    Classify this insurance claim into exactly one of:
    [Auto_Accident, Health_Bill, Property_Damage]

    - Auto_Accident   : Vehicle collision, damage to a car, or accident-related auto claim.
    - Health_Bill     : Medical bill, hospital visit, or health-treatment reimbursement.
    - Property_Damage : Damage to home, building, or personal property (fire, flood, theft, etc.).

    Return ONLY one value: "Auto_Accident", "Health_Bill", or "Property_Damage".
    No extra text.

    Claim Data: {state['claim_data']}
    """)
    claim_type = response.content.strip()
    print(f"ClassifierAgent --> Claim Type: {claim_type}")
    return {"claim_type": claim_type}


def decide_and_invoke_tool(state: State):
    response = llm_with_tools.invoke(f"""
    Invoke exactly ONE tool based on the claim type:
    - If claim_type == "Auto_Accident"    → invoke auto_accident_tool
    - If claim_type == "Health_Bill"      → invoke health_bill_tool
    - If claim_type == "Property_Damage"  → invoke property_damage_tool

    claim_type: {state['claim_type']}
    claim_data: {state['claim_data']}
    """)

    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        print(f"SettlementAgent --> Invokes {tool_name}")
        tool_output = tools_by_name[tool_name].invoke(tool_call["args"])
        print(f"Result: {tool_output}")
        return {"tool_used": tool_name, "tool_result": tool_output}


def verify_confidence(state: State):
    prompt = f"""
    Assign a confidence score (0.0 to 1.0) for how cleanly the tool output settles the claim.
    - High (0.8–1.0)   : Clean settlement, fully within policy, no ambiguity.
    - Medium (0.6–0.79): Partial coverage or borderline case.
    - Low (0.0–0.59)   : Denied, contested, or the payout is negative for the claimant.

    Prefer a score below 0.7 when: claim is denied, only partially covered, deductible not met,
    damage is Major or Total_Loss, or the payout hits the policy limit.

    Return ONLY a single numeric value. No extra text.
    Claim Type: {state['claim_type']}
    Tool Output: {state['tool_result']}
    """
    response = llm.invoke(prompt)
    conf = float(response.content.strip())
    print(f"VerifierAgent --> Confidence: {conf}")
    return {"confidence": conf}


def adjuster_review(state: State):
    value = interrupt({
        "claim_data": state["claim_data"],
        "tool_output": state["tool_result"],
        "confidence": state["confidence"]
    })
    print(f"Adjuster Note: {value}")
    return {"adjuster_note": value}


def generate_claim_decision(state: State):
    response = llm.invoke(f"""
    Write a professional claim decision letter for the claimant.

    Claim Type      : {state['claim_type']}
    Tool Result     : {state['tool_result']}
    Confidence Score: {state['confidence']}
    Adjuster Note   : {state.get('adjuster_note', '')}

    Format EXACTLY:
    Claim Type:
    Tool Output:
    Confidence:
    Adjuster Note: "Not Required" if empty, otherwise show the note.
    Claim Decision: two-line professional, claimant-facing conclusion and next steps.
    """)
    print("DecisionAgent --> Claim Decision Generated")
    print(response.content)
    return {"decision_letter": response.content}

def needs_adjuster(state: State):
        return "adjuster_review" if state["confidence"] < 0.7 else "generate_claim_decision"

# -------------------------------------------------------------------
# GRAPH BUILDER
# -------------------------------------------------------------------
def build_graph():
    workflow = StateGraph(State)

    workflow.add_node("classify_claim", classify_claim)
    workflow.add_node("decide_and_invoke_tool", decide_and_invoke_tool)
    workflow.add_node("verify_confidence", verify_confidence)
    workflow.add_node("adjuster_review", adjuster_review)
    workflow.add_node("generate_claim_decision", generate_claim_decision)

    workflow.add_edge(START, "classify_claim")
    workflow.add_edge("classify_claim", "decide_and_invoke_tool")
    workflow.add_edge("decide_and_invoke_tool", "verify_confidence")

    

    workflow.add_conditional_edges(
        "verify_confidence",
        needs_adjuster,
        {
            "adjuster_review": "adjuster_review",
            "generate_claim_decision": "generate_claim_decision"
        }
    )
    workflow.add_edge("adjuster_review", "generate_claim_decision")
    workflow.add_edge("generate_claim_decision", END)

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
def run_test(app, claim_data, thread_id="test_thread"):
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke({"claim_data": claim_data}, config=config)
    print("\nInitial Output:\n", result)

    # If an interrupt fired, automatically resume with adjuster feedback
    if "__interrupt__" in result:
        print("\n--- Interrupt fired ---")
        print("Interrupt payload:", result["__interrupt__"])
        note = input("\nEnter senior adjuster note: ")
        result = app.invoke(Command(resume=note), config=config)
        print("\nFinal Output:\n", result)

    return result


def main():
    app = build_graph()

    # Display the graph before running any test cases
    display_graph(app)

    # ---------------- TEST CASE 1 ----------------
    print("\n========== TEST CASE 1: Auto Accident (clean) ==========")
    claim_data = {
        "description": "Rear-ended at a traffic light. Bumper and trunk damage.",
        "damage_estimate": 4200,
        "coverage_limit": 15000,
        "deductible": 500,
        "bill_amount": 0,
        "deductible_remaining": 0,
        "coverage_percent": 0,
        "damage_type": "None",
        "damage_amount": 0,
        "policy_limit": 0
    }

    run_test(app, claim_data, "claim_test_1")

    # ---------------- TEST CASE 2 ----------------
    print("\n========== TEST CASE 2: Health Bill (HIL expected) ==========")
    claim_data_2 = {
        "description": "ER visit after minor fall. Bill is only slightly above my remaining deductible.",
        "damage_estimate": 0,
        "coverage_limit": 0,
        "deductible": 0,
        "bill_amount": 850,
        "deductible_remaining": 800,
        "coverage_percent": 70,
        "damage_type": "None",
        "damage_amount": 0,
        "policy_limit": 0
    }

    run_test(app, claim_data_2, "claim_test_2")


if __name__ == "__main__":
    main()