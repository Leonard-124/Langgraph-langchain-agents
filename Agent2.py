#React Agent  --> Reasoning and acting agent
#Objectives
#1Learn how to create Tools in langgraph
#2How to create react graph 3Work with different types of Messages such as ToolMessages
#Test out robustness of our graph
#Main Goal --> Create a robust React Agent

from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage # foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage #Message for providing instructions to the LLM
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages # Is a reducer function
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv()
#Annotated - provides additional context without affecting the type itself
# Sequence - To automatically handle the state update for sequences such as by adding new messages to a chat history
 # Reducer function --> Controls how updates from nodes are combined with the exiisting state. # It tells us how to merge new data into the current state #without a reducer, updates would have replaced the existing value entirely!
#@tool --> Is a decorator that tells python the func is special


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def add(a: int, b:int):
    """This is an addition function that adds 2 numbers together"""

    return a + b

def subtract(a: int, b:int):
    """Subtraction function"""

    return a - b

def multiply(a: int, b:int):
    """Multiplication function"""

    return a * b

tools = [add, subtract, multiply]

model = ChatOpenAI(model = "gpt-4o").bind_tools(tools)

def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are my AI assistant, please answer my query to the best of your ability."
    )

    response = model.invoke([system_prompt] + state["messages"]) # type: ignore
    return {"messages": [response]} #compact way of writing updated state

    # response = model.invoke(["You are my AI assistant, please answer my query to the best of your ability."])
    # return {"message":[response]}

def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls: # type: ignore
        return "end"
    
    else:
        return "continue"

graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)


tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)
 
graph.add_edge("tools", "our_agent")

app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 40 + 7 multiply the result by 0.67 and subtract by 7 then tell me a joke and a proverb.")]}
print_stream(app.stream(inputs, stream_mode="values")) # type: ignore

#########React Graph#######3