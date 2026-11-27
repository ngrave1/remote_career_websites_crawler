import asyncio

from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, MessagesState, StateGraph
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="local",
    model="home-llm",
    max_tokens=512,
    timeout=120,
    max_retries=1,
    use_responses_api=False,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
    },
)

async def analyse(state: MessagesState):
    answer = await llm.ainvoke(
        [SystemMessage("Ты анализируешь вакансии"),
        *state["messages"]]
    )
    return {"messages": [answer]}

builder = StateGraph(MessagesState)
builder.add_node("analyse", analyse)
builder.add_edge(START, "analyse")
builder.add_edge("analyse", END)

graph = builder.compile()

async def main(): 
    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Какие навыки нужны для LLM Engineer?"
                )
            ]
        }
    )
    answer = result["messages"][-1]
    print(answer.content)
    print(answer.usage_metadata)

if __name__ == "__main__":
    asyncio.run(main())