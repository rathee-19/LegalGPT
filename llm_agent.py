import logging
import sys
from typing import Annotated, TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain.callbacks import FileCallbackHandler

# LangGraph Imports
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from core.tools import get_all_tools
from core.guardrails import is_prompt_injection
import config

# --- 1. Define the State ---
class AgentState(TypedDict):
    # The 'add_messages' annotation ensures new messages are appended to the history
    # rather than overwriting it. This replaces ConversationBufferMemory.
    messages: Annotated[list[BaseMessage], add_messages]

def build_agent_graph():
    """
    Builds the LangGraph state machine.
    """
    print("Building LangGraph agent...")

    # 1. Initialize LLM and Tools
    llm = ChatGroq(
        model=config.LLM_MODEL,
        temperature=0,
        max_retries=2,
        api_key=config.GROQ_API_KEY,
        # We can attach callbacks here or during invocation
        callbacks=[FileCallbackHandler(config.LOG_FILE)]
    )
    
    tools = get_all_tools()
    
    # Bind tools to the LLM (This replaces the internal logic of create_tool_calling_agent)
    llm_with_tools = llm.bind_tools(tools)

    # 2. Define Nodes
    
    def chatbot_node(state: AgentState):
        """
        The node responsible for calling the LLM.
        """
        # We can inject the system prompt here if the history is empty, 
        # or ensure it's always the first context provided to the model.
        messages = state["messages"]
        
        # If the system prompt isn't in the history, prepending it logic creates a cleaner graph
        # but for simplicity, we rely on the graph state.
        
        # Call LLM
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # ToolNode is a prebuilt LangGraph node that executes tools based on LLM output
    tool_node = ToolNode(tools)

    # 3. Define the Graph Structure
    workflow = StateGraph(AgentState)

    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", tool_node)

    # 4. Define Edges
    workflow.add_edge(START, "chatbot")
    
    # Conditional edge:
    # If LLM requests a tool -> go to "tools" node
    # If LLM returns text -> go to END
    workflow.add_conditional_edges(
        "chatbot",
        tools_condition,
    )
    
    # After tools run, feed result back to chatbot
    workflow.add_edge("tools", "chatbot")

    # 5. Setup Memory (Checkpointer)
    # This replaces ConversationBufferMemory. It persists state between graph runs.
    memory = MemorySaver()

    # Compile the graph
    app = workflow.compile(checkpointer=memory)
    
    print("Agent graph built successfully.")
    return app

def main():
    """
    Main function to run the chat loop.
    """
    # setup logging
    logging.basicConfig(filename=config.LOG_FILE, level=logging.INFO)
    
    # config checks
    if not config.GROQ_API_KEY:
        print("FATAL ERROR: GROQ_API_KEY not found. Please check your .env file.")
        return
        
    if not config.TAVILY_API_KEY:
        print("WARNING: TAVILY_API_KEY is not set. Web search is disabled!")

    # build graph
    try:
        agent_graph = build_agent_graph()
    except Exception as e:
        print(f"FATAL ERROR: Could not build agent. {e}")
        return

    # Define a thread ID for memory persistence
    # In a real app, this would be a user_id or session_id
    config_settings = {"configurable": {"thread_id": "console_user_session"}}
    
    # Initialize conversation with System Prompt
    # We send this implicitly by checking history or just starting the logic.
    # Here, we rely on the LLM receiving the system message in the first turn if needed,
    # OR we can manually add it to the 'messages' list on the very first run.
    
    # Let's add the system prompt to the state right away if this is a fresh session
    # (In a persistent DB you'd check if history exists, here strictly in-memory)
    system_msg = SystemMessage(content=config.SYSTEM_PROMPT)

    print(f"\nReference Thread ID: {config_settings['configurable']['thread_id']}")
    
    # chat loop
    try:
        # We track if it's the first message to inject System Prompt
        first_turn = True
        
        while True:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit"]:
                print("Exiting...")
                break
            
            # Guardrails
            if is_prompt_injection(user_input):
                print("\nAgent: I cannot process your request [PROMPT INJECTION DETECTED!]")
                continue
            
            # Prepare inputs
            msgs = [HumanMessage(content=user_input)]
            
            if first_turn:
                # Prepend system message only on the very first interaction of this runtime
                msgs.insert(0, system_msg)
                first_turn = False

            try:
                # Run the graph
                # stream_mode="values" yields the updated state after every node
                events = agent_graph.stream(
                    {"messages": msgs}, 
                    config_settings, 
                    stream_mode="values"
                )
                
                # Iterate through the stream to find the final response
                final_response = None
                for event in events:
                    # event["messages"] contains the list of messages at that step
                    if "messages" in event:
                        last_msg = event["messages"][-1]
                        # If it's an AI message and has content (and no tool calls usually implies final answer)
                        if isinstance(last_msg, BaseMessage) and last_msg.type == "ai" and last_msg.content:
                            final_response = last_msg.content
                            
                if final_response:
                    print(f"\nAgent: {final_response}")
                    
            except Exception as e:
                print(f"Error during agent invocation: {e}")
                # import traceback
                # traceback.print_exc()
                
    except KeyboardInterrupt:
        print("\nExiting... (Keyboard Interrupt)")

if __name__ == "__main__":
    main()