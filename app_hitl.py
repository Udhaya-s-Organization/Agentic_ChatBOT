
from agentic_chatbot_hitl_backend import (
    chatbot,
    get_all_threads,
    ingest_rag_document
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    ToolMessage
)

from langgraph.types import Command

import streamlit as st
import uuid
import tempfile
import os
import json


# ============================================================
# 1. THREAD MANAGEMENT
# ============================================================

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []

    # Clear pending HITL approval
    st.session_state["pending_hitl"] = None

    add_thread(st.session_state["thread_id"])


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

            elif isinstance(item, str):
                text_parts.append(item)

        return "".join(text_parts)

    return str(content)


def format_arguments(arguments):

    if isinstance(arguments, dict):

        return json.dumps(
            arguments,
            indent=2,
            ensure_ascii=False
        )

    if isinstance(arguments, str):

        try:

            return json.dumps(
                json.loads(arguments),
                indent=2,
                ensure_ascii=False
            )

        except (ValueError, TypeError):

            return arguments

    return str(arguments)


# ============================================================
# 3. HITL INTERRUPT MANAGEMENT
# ============================================================

def get_pending_interrupt(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        state_snapshot = chatbot.get_state(config)

        # Check direct interrupts
        direct_interrupts = getattr(
            state_snapshot,
            "interrupts",
            ()
        ) or ()

        if direct_interrupts:
            return direct_interrupts[0]


        # Check interrupts inside graph tasks
        tasks = getattr(
            state_snapshot,
            "tasks",
            ()
        ) or ()

        for task in tasks:

            task_interrupts = getattr(
                task,
                "interrupts",
                ()
            ) or ()

            if task_interrupts:
                return task_interrupts[0]


    except Exception as error:

        st.warning(
            f"Could not check pending approval: {error}"
        )

    return None


def save_pending_interrupt(thread_id, interrupt_object):

    st.session_state["pending_hitl"] = {

        "thread_id": thread_id,

        "prompt": str(interrupt_object.value)

    }


def sync_pending_interrupt(thread_id):

    pending_interrupt = get_pending_interrupt(thread_id)

    if pending_interrupt is not None:

        save_pending_interrupt(
            thread_id,
            pending_interrupt
        )

    else:

        current_pending = st.session_state.get(
            "pending_hitl"
        )

        if (
            current_pending is not None
            and current_pending.get("thread_id") == thread_id
        ):

            st.session_state["pending_hitl"] = None


# ============================================================
# 4. TOOL STREAMING HANDLER
# ============================================================

def stream_agent_response(input_data, config):

    # Maintain tool execution status
    tool_statuses = {}

    # Store tool arguments while streaming
    tool_arguments = {}

    # Map actual tool-call IDs to their status keys
    tool_id_mapping = {}

    tool_counter = 0

    tool_container = st.container()


    def get_tool_status(tool_id, tool_name):

        nonlocal tool_counter

        if tool_id in tool_id_mapping:

            return tool_statuses[
                tool_id_mapping[tool_id]
            ]


        tool_counter += 1

        status_key = tool_id or f"tool_{tool_counter}"

        if status_key not in tool_statuses:

            with tool_container:

                status = st.status(
                    f"🔧 Calling tool: {tool_name}",
                    expanded=True
                )

                status.write(
                    "**Tool call detected.**"
                )

            tool_statuses[status_key] = status

            tool_arguments[status_key] = {
                "name": tool_name,
                "args": ""
            }

        if tool_id:

            tool_id_mapping[tool_id] = status_key

        return tool_statuses[status_key]


    def process_tool_chunk(tool_chunk):

        tool_id = tool_chunk.get("id")

        tool_name = (
            tool_chunk.get("name")
            or "Unknown Tool"
        )

        tool_index = tool_chunk.get("index", 0)

        # Use index when the ID has not arrived yet
        status_key = tool_id or f"index_{tool_index}"

        status = get_tool_status(
            status_key,
            tool_name
        )

        # Accumulate partial arguments
        partial_args = tool_chunk.get("args")

        if partial_args:

            tool_arguments[status_key]["args"] += partial_args

        # Update tool name
        if tool_name != "Unknown Tool":

            tool_arguments[status_key]["name"] = tool_name

        # Display current arguments
        current_args = tool_arguments[status_key]["args"]

        if current_args:

            status.write(
                "**Tool arguments received:**"
            )

            status.code(
                current_args,
                language="json"
            )


    # ========================================================
    # START LANGGRAPH STREAMING
    # ========================================================

    for message_chunk, metadata in chatbot.stream(

        input_data,

        config=config,

        stream_mode="messages"

    ):

        # ----------------------------------------------------
        # CASE 1: AI MESSAGE CHUNK
        # ----------------------------------------------------

        if isinstance(message_chunk, AIMessageChunk):

            # Detect tool calls
            tool_call_chunks = (
                getattr(
                    message_chunk,
                    "tool_call_chunks",
                    []
                ) or []
            )

            for tool_chunk in tool_call_chunks:

                process_tool_chunk(tool_chunk)


            # Some models emit complete tool calls
            # rather than partial tool-call chunks.
            complete_calls = getattr(
                message_chunk,
                "tool_calls",
                []
            ) or []

            for call in complete_calls:

                tool_id = call.get("id")

                tool_name = call.get(
                    "name",
                    "Unknown Tool"
                )

                status = get_tool_status(
                    tool_id,
                    tool_name
                )

                arguments = call.get("args", {})

                status.write(
                    "**Tool arguments:**"
                )

                status.code(
                    format_arguments(arguments),
                    language="json"
                )

                if tool_id:

                    tool_id_mapping[tool_id] = tool_id

                tool_arguments[
                    tool_id or tool_name
                ] = {
                    "name": tool_name,
                    "args": arguments
                }


            # Stream normal assistant text
            text_content = extract_text(
                message_chunk.content
            )

            if text_content:

                yield text_content


        # ----------------------------------------------------
        # CASE 2: TOOL EXECUTION RESULT
        # ----------------------------------------------------

        elif isinstance(message_chunk, ToolMessage):

            tool_name = (
                message_chunk.name or "Unknown Tool"
            )

            tool_id = message_chunk.tool_call_id

            status_key = tool_id_mapping.get(
                tool_id,
                tool_id
            )

            status = tool_statuses.get(status_key)

            # Create status if the tool call was not detected
            if status is None:

                status = get_tool_status(
                    tool_id,
                    tool_name
                )


            # Display actual tool result
            tool_result = extract_text(
                message_chunk.content
            )

            status.write(
                "**Tool execution result:**"
            )

            status.write(tool_result)


            # Mark tool execution complete
            status.update(
                label=f"✅ {tool_name} completed",
                state="complete",
                expanded=False
            )


        # ----------------------------------------------------
        # CASE 3: COMPLETE AI MESSAGE
        # ----------------------------------------------------

        elif isinstance(message_chunk, AIMessage):

            if message_chunk.tool_calls:
                continue

            text_content = extract_text(
                message_chunk.content
            )

            if text_content:

                yield text_content


# ============================================================
# 5. RESUME HUMAN APPROVAL
# ============================================================

def resume_hitl_execution(decision):

    pending_hitl = st.session_state.get(
        "pending_hitl"
    )

    if not pending_hitl:

        st.warning(
            "There is no pending approval request."
        )

        return


    interrupted_thread_id = pending_hitl["thread_id"]


    resume_config = {

        "configurable": {
            "thread_id": interrupted_thread_id
        },

        "metadata": {
            "thread_id": interrupted_thread_id
        },

        "run_name": "hitl_resume_trace"

    }


    try:

        with st.chat_message("assistant"):

            st.write(
                "🔄 Resuming LangGraph execution..."
            )

            # Resume execution with the user's decision
            resumed_ai_message = st.write_stream(

                stream_agent_response(
                    Command(resume=decision),
                    resume_config
                )

            )


        # Check whether another approval is required
        next_interrupt = get_pending_interrupt(
            interrupted_thread_id
        )


        if next_interrupt is not None:

            save_pending_interrupt(
                interrupted_thread_id,
                next_interrupt
            )

            st.warning(
                "Another human approval is required."
            )

        else:

            st.session_state["pending_hitl"] = None


        # Save resumed assistant response
        if resumed_ai_message:

            st.session_state["message_history"].append({

                "role": "assistant",

                "content": resumed_ai_message

            })


        st.rerun()


    except Exception as error:

        st.error(
            f"Could not resume execution: {error}"
        )


# ============================================================
# 6. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Agentic RAG Chatbot with HITL",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic Chatbot with LangGraph")

st.caption(
    "RAG + Tool Calling + Human-in-the-Loop"
)


# ============================================================
# 7. INITIALIZE SESSION STATE
# ============================================================

if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = get_all_threads()


if "pending_hitl" not in st.session_state:

    st.session_state["pending_hitl"] = None


add_thread(st.session_state["thread_id"])


# Restore approval after refresh
sync_pending_interrupt(
    st.session_state["thread_id"]
)


# ============================================================
# 8. SIDEBAR - CONVERSATION MANAGEMENT
# ============================================================

st.sidebar.title("💬 My Conversations")


if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True
):

    reset_chat()

    st.rerun()


st.sidebar.divider()


for thread_id in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(
        str(thread_id),
        key=thread_id,
        use_container_width=True
    ):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for message in messages:

            if isinstance(message, HumanMessage):

                temp_messages.append({

                    "role": "user",

                    "content": extract_text(
                        message.content
                    )

                })


            elif isinstance(message, AIMessage):

                # Ignore tool-call-only messages
                if message.tool_calls:
                    continue

                content = extract_text(
                    message.content
                )

                if content:

                    temp_messages.append({

                        "role": "assistant",

                        "content": content

                    })


        st.session_state["message_history"] = temp_messages


        # Restore pending HITL for selected conversation
        sync_pending_interrupt(thread_id)

        st.rerun()


# ============================================================
# 9. DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ============================================================
# 10. HUMAN APPROVAL INTERFACE
# ============================================================

pending_hitl = st.session_state.get(
    "pending_hitl"
)


current_thread_has_pending_hitl = (

    pending_hitl is not None

    and pending_hitl.get("thread_id")
    == st.session_state["thread_id"]

)


if current_thread_has_pending_hitl:

    st.divider()

    st.warning(
        "🧑 Human approval required"
    )

    st.info(
        pending_hitl["prompt"]
    )


    approve_column, reject_column = st.columns(2)


    # APPROVE PURCHASE
    with approve_column:

        if st.button(
            "✅ Approve Purchase",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True
        ):

            resume_hitl_execution("yes")


    # REJECT PURCHASE
    with reject_column:

        if st.button(
            "❌ Reject Purchase",
            key=f"reject_{st.session_state['thread_id']}",
            use_container_width=True
        ):

            resume_hitl_execution("no")


# ============================================================
# 11. PDF UPLOAD + CHAT INPUT
# ============================================================

submission = st.chat_input(

    "Ask a question or upload a PDF...",

    accept_file=True,

    file_type=["pdf"],

    disabled=current_thread_has_pending_hitl

)


user_input = None


if submission:

    user_input = submission.text.strip()

    uploaded_files = submission.files


    # --------------------------------------------------------
    # PDF INGESTION
    # --------------------------------------------------------

    if uploaded_files:

        for uploaded_pdf in uploaded_files:

            temporary_file_path = None

            try:

                # Create temporary PDF file
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temporary_file:

                    temporary_file.write(
                        uploaded_pdf.getvalue()
                    )

                    temporary_file_path = temporary_file.name


                # Start RAG document ingestion
                with st.status(
                    f"📄 Processing {uploaded_pdf.name}...",
                    expanded=True
                ) as pdf_status:

                    st.write(
                        "Reading PDF document..."
                    )

                    # Backend handles document loading,
                    # splitting, embeddings and vector storage.
                    ingest_rag_document(
                        temporary_file_path
                    )

                    pdf_status.update(

                        label=(
                            f"✅ {uploaded_pdf.name} "
                            "indexed successfully"
                        ),

                        state="complete",

                        expanded=False

                    )


                st.toast(
                    f"{uploaded_pdf.name} processed successfully!",
                    icon="✅"
                )


            except Exception as error:

                st.error(
                    f"PDF processing failed: {error}"
                )


            finally:

                if (
                    temporary_file_path
                    and os.path.exists(temporary_file_path)
                ):

                    os.remove(temporary_file_path)


# ============================================================
# 12. PROCESS USER QUESTION
# ============================================================

if user_input:

    # --------------------------------------------------------
    # Save user message
    # --------------------------------------------------------

    st.session_state["message_history"].append({

        "role": "user",

        "content": user_input

    })


    with st.chat_message("user"):

        st.markdown(user_input)


    # --------------------------------------------------------
    # LangGraph configuration
    # --------------------------------------------------------

    CONFIG = {

        "configurable": {

            "thread_id": st.session_state["thread_id"]

        },

        "metadata": {

            "thread_id": st.session_state["thread_id"]

        },

        "run_name": "agentic_rag_hitl_chat"

    }


    # --------------------------------------------------------
    # Assistant response
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        try:

            # Stream AI response and tool execution details
            ai_message = st.write_stream(

                stream_agent_response(

                    {
                        "messages": [
                            HumanMessage(content=user_input)
                        ]
                    },

                    CONFIG

                )

            )


            # Check for pending HITL interrupt
            pending_interrupt = get_pending_interrupt(
                st.session_state["thread_id"]
            )


            if pending_interrupt is not None:

                save_pending_interrupt(
                    st.session_state["thread_id"],
                    pending_interrupt
                )

                st.warning(
                    "⚠️ Waiting for human approval. "
                    "Please use the approval buttons below."
                )


            # Save assistant response
            if ai_message:

                st.session_state["message_history"].append({

                    "role": "assistant",

                    "content": ai_message

                })


        except Exception as error:

            st.error(
                f"Chatbot execution failed: {error}"
            )


    # Show approval controls immediately after interruption
    if (
        st.session_state.get("pending_hitl") is not None
        and st.session_state["pending_hitl"].get("thread_id")
        == st.session_state["thread_id"]
    ):

        st.rerun()
