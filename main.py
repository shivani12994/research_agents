import operator
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langgraph.graph.message import add_messages

from agents import get_orchestrator_agent, get_llm
from tools import tools

# 1. Define State
# The state is the shared memory of our multi-agent system.
class ResearchState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    research_summary: str

# 2. Node Functions (The Agents)
def orchestrator_node(state: ResearchState):
    """The PI agent that plans the research and synthesizes the findings."""
    orchestrator = get_orchestrator_agent()
    # The PI looks at the conversation history
    decision = orchestrator.invoke({"messages": state["messages"]})
    
    if decision.next_action == "scout":
        # Ask the scout to find papers
        return {"messages": [AIMessage(content=f"Scout, please search for: {decision.instructions_or_summary}")]}
    else:
        # We have enough info, populate the summary
        return {"research_summary": decision.instructions_or_summary}

def scout_node(state: ResearchState):
    """The Scout agent that has access to ArXiv."""
    llm = get_llm()
    # We use LangGraph's built-in ReAct agent for the scout since it natively supports tools
    scout_agent = create_react_agent(
        llm, 
        tools=tools, 
        state_modifier="You are a Literature Scout. Search ArXiv for the requested topic and summarize the relevant papers. Provide titles, authors, and key findings."
    )
    
    # Pass the last message (the Orchestrator's instructions) to the scout
    last_msg = state["messages"][-1]
    
    # Run the scout's internal graph
    result = scout_agent.invoke({"messages": [last_msg]})
    
    # Return the scout's final response back to the global state
    final_response_msg = result["messages"][-1]
    return {"messages": [AIMessage(content=final_response_msg.content)]}

# 3. Edge Functions
def route_orchestrator(state: ResearchState) -> str:
    """Decides if we loop to the scout or exit."""
    if state.get("research_summary"):
        return END
    return "scout"

# 4. Build the Graph
def build_research_graph():
    workflow = StateGraph(ResearchState)
    
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("scout", scout_node)
    
    workflow.set_entry_point("orchestrator")
    
    workflow.add_conditional_edges("orchestrator", route_orchestrator)
    workflow.add_edge("scout", "orchestrator")
    
    return workflow.compile()

if __name__ == "__main__":
    import sys
    topic = sys.argv[1] if len(sys.argv) > 1 else "Agentic workflows for Large Language Models"
    
    print(f"=========================================")
    print(f"🤖 Starting Research on: '{topic}'")
    print(f"=========================================\n")
    
    graph = build_research_graph()
    initial_state = {"messages": [HumanMessage(content=f"Research topic: {topic}")]}
    
    # We stream the events so we can see the multi-agent execution live
    for event in graph.stream(initial_state, {"recursion_limit": 10}):
        for node, values in event.items():
            print(f"\n--- Output from {node.upper()} ---")
            if "messages" in values:
                # Print the latest message added to state
                print(values["messages"][-1].content)
            elif "research_summary" in values:
                print("\n=== 📚 FINAL RESEARCH SUMMARY ===")
                print(values["research_summary"])
