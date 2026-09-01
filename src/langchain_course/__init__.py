from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
import getpass
import os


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
    return "Tokyo weather is sunny"

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
    # other params...
)
tools = [search]
agent = create_agent(model=llm,tools=tools)




def main() -> None:
    print("Hello from langchain-course!");
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in Tokyo")})
    print(result);

if __name__ == "__main__":
    main()