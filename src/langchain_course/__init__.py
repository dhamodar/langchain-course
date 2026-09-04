from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for a source used by the agent"""

    url:str = str()

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer:str = Field(description="the agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used for generate answers")


llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

tools = [
    TavilySearch()
]

agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse
)


def main() -> None:
    print("Hello from langchain-course!")

    result = agent.invoke({
        "messages": [
            HumanMessage(
                content=(
                    "search for 1 job postiings for an ai engineer using langchain on linkedin "
                )
            )
        ]
    })

    print(result)


if __name__ == "__main__":
    main()