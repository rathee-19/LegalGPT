# app.py
import streamlit as st
import re
from pathlib import Path
import time
import uuid
import json
from typing import Optional, List, Tuple
from datetime import datetime
import config
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from llm_agent import build_agent_graph
from core.guardrails import is_prompt_injection

SESSION_STORE_DIR = config.BASE_DIR / "session_store"
SESSION_STORE_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_ASSISTANT_MESSAGE = {
    "role": "assistant",
    "content": "Hi! I am your expert consultant on the Criminal Laws detailed in the Indian Penal Code. How can I help you?"
}


def _trigger_rerun():
    rerun_fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if rerun_fn:
        rerun_fn()

# sets the browser tab title, icon, and layout.
st.set_page_config(
    page_title="Legal SME Agent",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="auto"
)

# light or dark mode is handled automatically by streamlit 

# agent initialization
# We use @st.cache_resource to load the agent only ONCE.
# This is the most important step for performance.
@st.cache_resource
def load_agent_executor():
    """
    Loads the LangGraph agent once and returns the compiled graph.
    """
    # Check for critical API keys
    if not config.GROQ_API_KEY:
        st.error("FATAL ERROR: GROQ_API_KEY not found. Please check your .env file.")
        st.stop()

    if not config.PINECONE_API_KEY:
        st.warning("PINECONE_API_KEY not found. Certain RAG features may not work.")
        
    if not config.TAVILY_API_KEY:
        st.warning("TAVILY_API_KEY not set. Web search tool will be disabled.")
        
    print("--- [Streamlit App] Initializing Agent (run once) ---")
    try:
        agent_graph = build_agent_graph()
        return agent_graph
    except Exception as e:
        st.error(f"FATAL ERROR: Could not build agent. {e}")
        st.stop()


def ensure_agent_session_state():
    """Initializes thread config and first-turn tracking for the agent."""
    if "agent_thread_config" not in st.session_state:
        thread_id = st.session_state.get("active_session_id") or f"streamlit_session_{uuid.uuid4()}"
        st.session_state.agent_thread_config = {
            "configurable": {
                "thread_id": thread_id
            }
        }
        st.session_state.setdefault("active_session_id", thread_id)
    if "agent_first_turn" not in st.session_state:
        st.session_state.agent_first_turn = True


def _get_session_store_path() -> Path:
    ensure_agent_session_state()
    thread_id = st.session_state.agent_thread_config["configurable"]["thread_id"]
    safe_thread_id = thread_id.replace("/", "_")
    return SESSION_STORE_DIR / f"{safe_thread_id}.json"


def persist_session_history():
    """Persists chat history to disk for future sessions."""
    storage_path = _get_session_store_path()
    data = {
        "messages": st.session_state.get("messages", []),
        "updated_at": time.time(),
    }
    try:
        storage_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    except Exception as exc:
        st.warning(f"Could not persist session history: {exc}")


def _derive_session_title(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            text = (msg.get("content") or "").strip()
            if text:
                return text[:60] + ("…" if len(text) > 60 else "")
    return "Untitled conversation"


def list_saved_sessions():
    sessions = []
    for path in SESSION_STORE_DIR.glob("*.json"):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        messages = payload.get("messages", [])
        sessions.append({
            "id": path.stem,
            "path": path,
            "updated_at": payload.get("updated_at", path.stat().st_mtime),
            "title": _derive_session_title(messages),
        })
    sessions.sort(key=lambda item: item["updated_at"], reverse=True)
    return sessions


def _format_session_label(meta: dict) -> str:
    timestamp = meta.get("updated_at")
    if timestamp:
        ts = datetime.fromtimestamp(timestamp).strftime("%b %d, %H:%M")
    else:
        ts = "Unknown time"
    return f"{meta.get('title', 'Conversation')} · {ts}"


def switch_session(session_id: Optional[str] = None):
    """Switches active session. If session_id is None, starts a new chat."""
    if session_id is None:
        new_id = f"streamlit_session_{uuid.uuid4()}"
        st.session_state.active_session_id = new_id
        st.session_state.agent_thread_config = {
            "configurable": {"thread_id": new_id}
        }
        st.session_state.agent_first_turn = True
        st.session_state.messages = [DEFAULT_ASSISTANT_MESSAGE]
        persist_session_history()
        return

    target_path = SESSION_STORE_DIR / f"{session_id}.json"
    if not target_path.exists():
        st.warning("Selected session does not exist anymore. Starting a new chat.")
        switch_session(None)
        return

    try:
        payload = json.loads(target_path.read_text())
    except Exception as exc:
        st.warning(f"Could not load session: {exc}. Starting a new chat.")
        switch_session(None)
        return

    st.session_state.active_session_id = session_id
    st.session_state.agent_thread_config = {
        "configurable": {"thread_id": session_id}
    }
    st.session_state.agent_first_turn = False
    messages = payload.get("messages") or [DEFAULT_ASSISTANT_MESSAGE]
    st.session_state.messages = messages


def ensure_active_session(saved_sessions: list[dict]):
    """Ensures there is an active session selected."""
    if st.session_state.get("active_session_id"):
        return
    if saved_sessions:
        switch_session(saved_sessions[0]["id"])
    else:
        switch_session(None)


def render_session_sidebar(saved_sessions: list[dict]):
    st.sidebar.header("💬 Conversations")
    if st.sidebar.button("➕ New chat", use_container_width=True):
        switch_session(None)
        _trigger_rerun()

    if not saved_sessions:
        st.sidebar.info("No saved conversations yet.")
        return

    labels = {meta["id"]: _format_session_label(meta) for meta in saved_sessions}
    options = [meta["id"] for meta in saved_sessions]
    current = st.session_state.get("active_session_id")
    index = options.index(current) if current in options else 0

    selected = st.sidebar.radio(
        "Select a session",
        options=options,
        index=index,
        format_func=lambda option: labels.get(option, option),
        label_visibility="collapsed",
    )

    if selected != current:
        switch_session(selected)
        _trigger_rerun()


def _stringify_message_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def run_agent_interaction(agent_graph, prompt: str) -> Tuple[str, List[str]]:
    """
    Sends the user's prompt to the LangGraph agent and returns:
        - final response text
        - list of tool output payloads (as strings) for post-processing
    """
    ensure_agent_session_state()

    messages = [HumanMessage(content=prompt)]

    if st.session_state.agent_first_turn:
        messages.insert(0, SystemMessage(content=config.SYSTEM_PROMPT))
        st.session_state.agent_first_turn = False

    events = agent_graph.stream(
        {"messages": messages},
        st.session_state.agent_thread_config,
        stream_mode="values"
    )

    final_response: Optional[str] = None
    tool_outputs: List[str] = []

    for event in events:
        message_history = event.get("messages", [])
        if not message_history:
            continue

        last_msg = message_history[-1]
        msg_type = getattr(last_msg, "type", None)
        if not isinstance(last_msg, BaseMessage) or not msg_type:
            continue

        parsed_content = _stringify_message_content(last_msg.content)

        if msg_type == "ai" and parsed_content.strip():
            final_response = parsed_content
        elif msg_type == "tool" and parsed_content:
            tool_outputs.append(parsed_content)

    if not final_response:
        # If the LLM just returns a tool call and then the final tool output 
        # is the last message, this might catch it if the LLM doesn't synthesize.
        # Check if the last tool output is a clean success path (from generate_report)
        if tool_outputs and Path(tool_outputs[-1]).is_absolute() and Path(tool_outputs[-1]).exists():
            final_response = f"File successfully processed: {tool_outputs[-1]}"

    if not final_response:
        raise RuntimeError("Agent did not return a response.")

    return final_response, tool_outputs

# chat history

def initialize_chat_history():
    """Sets up the session_state for messages if it doesn't exist."""
    ensure_agent_session_state()
    if "messages" not in st.session_state:
        st.session_state.messages = [DEFAULT_ASSISTANT_MESSAGE]
        persist_session_history()

def extract_file_paths(text: str) -> list:
    """
    Extracts file paths from the agent's response text.
    Handles both absolute paths and relative paths in generated_content directory.
    """
    file_paths = []
    
    # Pattern 1: Absolute paths (e.g., /Users/.../generated_content/file.pdf)
    absolute_pattern = r'(/[^\s<>"|?*]+\.(?:pdf|docx|txt|md))'
    absolute_matches = re.findall(absolute_pattern, text)
    file_paths.extend(absolute_matches)
    
    # Pattern 2: Relative paths in generated_content (e.g., generated_content/file.pdf)
    relative_pattern = r'(generated_content[/\\][^\s<>"|?*]+\.(?:pdf|docx|txt|md))'
    relative_matches = re.findall(relative_pattern, text)
    file_paths.extend(relative_matches)
    
    # Pattern 3: Dictionary-like structures (e.g., {"file_path": "...", ...})
    dict_pattern = r'["\']file_path["\']\s*:\s*["\']([^"\']+\.(?:pdf|docx|txt|md))["\']'
    dict_matches = re.findall(dict_pattern, text)
    file_paths.extend(dict_matches)
    
    # Pattern 4: Paths that might be in quotes or backticks
    quoted_pattern = r'["\'`]([^\s<>"|?*]*generated_content[^\s<>"|?*]*\.(?:pdf|docx|txt|md))["\'`]'
    quoted_matches = re.findall(quoted_pattern, text)
    file_paths.extend(quoted_matches)
    
    # Remove duplicates and normalize paths
    unique_paths = []
    seen = set()
    for path_str in file_paths:
        # Normalize the path
        path = Path(path_str)
        # Convert to absolute path if relative
        if not path.is_absolute():
            # Check if it's relative to generated_content
            if 'generated_content' in path_str:
                path = config.GENERATED_CONTENT_DIR / path.name
            else:
                path = config.GENERATED_CONTENT_DIR / path_str
        else:
            path = Path(path_str)
        
        path_str_normalized = str(path.resolve())
        if path_str_normalized not in seen and path.exists():
            seen.add(path_str_normalized)
            unique_paths.append(path)
    
    return unique_paths

def get_mime_type(file_path: Path) -> str:
    """Returns the appropriate MIME type for a file."""
    suffix = file_path.suffix.lower().strip('.')
    mime_map = {
        'pdf': 'application/pdf',
        'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'txt': 'text/plain',
        'md': 'text/markdown'
    }
    return mime_map.get(suffix, 'application/octet-stream')

def display_agent_response(response_text: str):
    """
    Displays the agent's response and automatically adds
    download buttons for any generated files.
    """
    # Display the text response
    st.markdown(response_text)
    
    # Extract file paths from the response
    file_paths = extract_file_paths(response_text)
    
    # Create download buttons for each file
    if file_paths:
        st.markdown("---")
        st.markdown("**📥 Generated Files:**")
        for file_path in file_paths:
            try:
                # Read the file data
                with open(file_path, "rb") as f:
                    file_data = f.read()
                
                # Create download button
                st.download_button(
                    label=f"📄 Download {file_path.name}",
                    data=file_data,
                    file_name=file_path.name,
                    mime=get_mime_type(file_path),
                    key=f"download_{file_path.name}_{int(time.time())}"  # Unique key to avoid conflicts
                )
            except Exception as e:
                st.error(f"Could not create download link for {file_path.name}: {e}")

# interface
st.title("⚖️ Legal SME Agent")
st.caption("An AI assistant for the Indian Penal Code, powered by Llama 3 and RAG.")
agent_executor = load_agent_executor()
saved_sessions = list_saved_sessions()
ensure_active_session(saved_sessions)
if not saved_sessions:
    saved_sessions = list_saved_sessions()
ensure_agent_session_state()
initialize_chat_history()
render_session_sidebar(saved_sessions)

# Display all past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            display_agent_response(message["content"])
        else:
            st.markdown(message["content"])

# invocation logic

if prompt := st.chat_input("Ask about an IPC section, request a report, or ask to send an email..."):  
  
    # 1. Add and display the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    persist_session_history()
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Run the Input Guardrail
    if is_prompt_injection(prompt):
        st.warning("Request blocked by security guardrail.")
        response_text = "I cannot process that request due to security policies."
        
        st.session_state.messages.append({"role": "assistant", "content": response_text})
        persist_session_history()
        with st.chat_message("assistant"):
            st.markdown(response_text)
        
    else:
        # 3. If safe, invoke the agent
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response_text, tool_outputs = run_agent_interaction(agent_executor, prompt)
                except Exception as e:
                    response_text = f"An error occurred while processing your request: {e}"
                    tool_outputs = []

            if tool_outputs:
                tool_file_paths = []
                for output in tool_outputs:
                    # Clean output check: if output is a clean absolute path and file exists, 
                    # use it to append to the final response for display.
                    clean_path = Path(output.strip())
                    if clean_path.is_absolute() and clean_path.exists():
                        tool_file_paths.append(clean_path)
                    
                    # Also use the original extract_file_paths for robustness (e.g., if a tool output contained a success/error message with a path)
                    tool_file_paths.extend(extract_file_paths(output))

                unique_paths = []
                seen_paths = set()
                for file_path in tool_file_paths:
                    if file_path not in seen_paths:
                        seen_paths.add(file_path)
                        unique_paths.append(file_path)
                        
                if unique_paths:
                    # Explicitly list generated files at the end of the response text
                    append_lines = "\n".join(f"📄 Generated file: `{path}`" for path in unique_paths)
                    if response_text.strip():
                        response_text = f"{response_text.rstrip()}\n\n{append_lines}"
                    else:
                        response_text = append_lines

            # 4. Add and display the agent's response (with download logic)
            st.session_state.messages.append({"role": "assistant", "content": response_text})
            persist_session_history()
            display_agent_response(response_text)