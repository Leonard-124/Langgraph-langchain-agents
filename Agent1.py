# from typing import TypedDict, List
# from langchain_core.messages import HumanMessage
# from langchain_openai import ChatOpenAI
# from langgraph.graph import StateGraph, START, END
# from dotenv import load_dotenv

# load_dotenv()

# class AgentState(TypedDict):
#     messages: List[HumanMessage]

# llm = ChatOpenAI(model="gpt-4o")

# def process(state: AgentState) -> AgentState:
#     response = llm.invoke(state["messages"])
#     print(f"\nAI: {response.content}")
#     return state


# graph = StateGraph(AgentState)
# graph.add_node("process", process)
# graph.add_edge(START, "process")
# graph.add_edge("process", END)
# agent = graph.compile()

# user_input = input("Enter: ")
# while user_input != "exit":
#     agent.invoke({"message": [HumanMessage(content=user_input)]})
#     user_input = input("Enter:")
###################################Agent 1#######################

#Bot 2
#Create a form of memory for our agent
import os
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

llm = ChatOpenAI(model="gpt-4o")

def process(state: AgentState) -> AgentState:
    """This node will solve the request you input"""
    response = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response.content))
    print(f"\nAI: {response.content}")
    #print("CURRENT STATE:", state["message"])

    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

conversation_history = []

user_input = input("Enter:")
while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})

    #print(result["messages"])
    conversation_history = result["messages"]

    user_input = input("Enter: ")

with open("logging.txt", "w") as file:
    file.write("Your Conversation Log: \n")
    for message in conversation_history:#Stores both AI and Human messages
        if isinstance(message, HumanMessage):
            file.write(f"You: {message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n\n")
    file.write("End of conversation")
print("Conversation saved to logging.txt") 
