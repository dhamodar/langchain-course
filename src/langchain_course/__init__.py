from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from tavily import TavilyClient


tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that query to search for 
    Args:
        query: The query to search for 
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    # return "Tokyo weather is sunny"
    return tavily.search(query=query)

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0,
    reasoning_effort="medium",
    max_tokens=None,
    timeout=None,
    max_retries=2,
)
tools = [search]
agent = create_agent(model=llm,tools=tools)




def main() -> None:
    print("Hello from langchain-course!");
    result = agent.invoke({"messages":HumanMessage(content="search for 3 job posting for AI engineer using langchain in bengaluru on naukri and list their details")})
    print(result);

if __name__ == "__main__":
    main()