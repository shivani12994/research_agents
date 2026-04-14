import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel
from typing import Literal

# Make sure we have an LLM. We default to gemini-1.5-flash for speed and cost.
def get_llm():
    if "GEMINI_API_KEY" not in os.environ and "GOOGLE_API_KEY" not in os.environ:
        raise ValueError("Please set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable.")
    
    # We use chat google generative AI
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

# The Orchestrator's job is to read the conversation and decide:
# 1. Do we need more literature? (route to Scout)
# 2. Do we have enough to write the final summary? (route to Finish)
class OrchestratorDecision(BaseModel):
    next_action: Literal["scout", "finish"]
    instructions_or_summary: str

def get_orchestrator_agent():
    llm = get_llm()
    structured_llm = llm.with_structured_output(OrchestratorDecision)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are the Principal Investigator (PI) of an AI research lab.\n"
                   "You are working with a Literature Scout to answer a research request.\n"
                   "Review the conversation history.\n"
                   "If you need papers searched, choose 'scout' and provide search instructions.\n"
                   "If the Scout has provided enough literature, choose 'finish' and provide the final comprehensive research summary based on the findings."),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    return prompt | structured_llm
