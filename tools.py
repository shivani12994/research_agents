from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities.arxiv import ArxivAPIWrapper

# We initialize the arxiv tool. This allows the agents to search the arxiv database for papers.
# We set top_k_results to 3 to keep the context size manageable for the LLM.
arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=1500)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

# We can expose a list of tools for the search agent
tools = [arxiv_tool]
