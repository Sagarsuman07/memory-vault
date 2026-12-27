import uuid

from langsmith import traceable
from functools import lru_cache
from threading import RLock

from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.prebuilt import (
    tools_condition,
)

from agent.state import (
    AgentState,
    MemoryScope,
)

from agent.nodes import (
    understand_query,
    agent_node,
    answer_node,
    should_summarize_conversation,
    summarize_conversation,
)

from agent.tools import create_tools

from agent.limits import (
    close_dangling_tool_calls,
    create_limited_tool_node,
    get_recursion_limit,
    route_after_tools,
)

from langgraph.errors import GraphRecursionError

from config.settings import settings
from database.database import _connection_failure

from database.repositories import (
    get_memory as get_memory_record,
    upsert_chat_thread,
    list_chat_threads,
    delete_chat_thread,
)


# ============================================================
# Persistent PostgreSQL Checkpointer
# ============================================================

_checkpoint_pool = None
_checkpointer = None
_checkpointer_lock = RLock()


def initialize_checkpointer():
    """Initialize one process-wide PostgreSQL checkpointer during app startup."""
    global _checkpoint_pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer
    with _checkpointer_lock:
        if _checkpointer is not None:
            return _checkpointer
        if not settings.DATABASE_URL:
            raise RuntimeError(
                "DATABASE_URL is required for PostgreSQL-backed LangGraph checkpoints."
            )
        pool = ConnectionPool(
            conninfo=settings.DATABASE_URL,
            min_size=1,
            max_size=2,
            timeout=settings.DB_POOL_TIMEOUT_SECONDS,
            kwargs={
                "autocommit": True,
                "connect_timeout": settings.DB_CONNECT_TIMEOUT_SECONDS,
                "sslmode": "require",
                "application_name": "memory-vault-checkpoints",
            },
            reconnect_timeout=settings.DB_CONNECT_TIMEOUT_SECONDS,
            open=False,
        )
        try:
            pool.open(wait=True, timeout=settings.DB_CONNECT_TIMEOUT_SECONDS + 2)
            checkpointer = PostgresSaver(pool)
            checkpointer.setup()
        except Exception as error:
            pool.close()
            raise _connection_failure(
                "Unable to initialize PostgreSQL LangGraph checkpoint storage.", error
            ) from error
        _checkpoint_pool = pool
        _checkpointer = checkpointer
    return _checkpointer


def delete_conversation_thread(user_id: str, thread_id: str) -> None:
    """Delete a user's LangGraph checkpoints and conversation registry entry."""
    validate_thread_id(user_id, thread_id)
    checkpointer = initialize_checkpointer()
    checkpointer.delete_thread(thread_id)
    delete_chat_thread(thread_id, user_id)


# ============================================================
# Thread ID
# ============================================================

def create_thread_id(
    user_id: str,
) -> str:

    if not user_id or not user_id.strip():

        raise ValueError(
            "User ID cannot be empty."
        )

    return (
        f"{user_id}:"
        f"{uuid.uuid4()}"
    )


def get_default_thread_id(
    user_id: str,
) -> str:

    if not user_id or not user_id.strip():

        raise ValueError(
            "User ID cannot be empty."
        )

    return (
        f"{user_id}:default"
    )


# ============================================================
# Thread Security
# ============================================================

def validate_thread_id(
    user_id: str,
    thread_id: str,
):

    if not user_id or not user_id.strip():

        raise ValueError(
            "User ID cannot be empty."
        )

    if not thread_id or not thread_id.strip():

        raise ValueError(
            "Thread ID cannot be empty."
        )

    expected_prefix = (
        f"{user_id}:"
    )

    if not thread_id.startswith(
        expected_prefix
    ):

        raise ValueError(
            "Thread does not belong "
            "to the current user."
        )


# ============================================================
# Memory Scope
# ============================================================

def build_memory_scope(
    user_id: str,
    memory_id: str | None = None,
) -> MemoryScope:

    if not user_id or not user_id.strip():

        raise ValueError(
            "User ID cannot be empty."
        )

    user_id = user_id.strip()

    # --------------------------------------------------------
    # Global scope
    # --------------------------------------------------------

    if memory_id is None:

        return {
            "user_id": user_id,
            "scope_type": "all",
            "memory_ids": None,
        }

    memory_id = memory_id.strip()

    if not memory_id:

        raise ValueError(
            "Memory ID cannot be empty."
        )

    # --------------------------------------------------------
    # Validate ownership
    # --------------------------------------------------------

    memory = get_memory_record(
        memory_id=memory_id,
        user_id=user_id,
    )

    if memory is None:

        raise ValueError(
            "Selected memory does not belong "
            "to the current user."
        )

    return {
        "user_id": user_id,
        "scope_type": "memory",
        "memory_ids": [
            memory_id
        ],
    }


def route_after_understand_query(state) -> str:
    """
    Route safe direct-answer intents around the agent/tool loop.
    Fail closed to the agent whenever a direct answer is unavailable.
    """
    # Creative-generation requests need no tools, but their answer is
    # generated by answer_node rather than by understand_query.
    if (
        state.get("intent") == "creative_generation"
        and state.get("needs_tools") is False
    ):
        return "answer"

    direct_answer = str(state.get("direct_answer") or "").strip()
    if state.get("needs_tools") is False and direct_answer:
        return "answer"
    return "agent"



def route_after_answer(state) -> str:
    """
    Check summary conditions after either direct or tool-backed answers.
    """
    if should_summarize_conversation(state):
        return "summarize"
    return "end"


# ============================================================
# Build Graph
# ============================================================

def build_agent_graph(
    user_id: str,
    memory_id: str | None = None,
    memory_scope: MemoryScope | None = None,
):
    """
    Authorization is validated on EVERY call (build_memory_scope checks
    that the memory belongs to the user). Only the compiled graph is
    cached, so no per-request security check is skipped.
    """

    # Always reconstruct the authorized scope from the canonical arguments.
    # A caller-supplied TypedDict is not an authorization credential.
    authorized_scope = build_memory_scope(
        user_id=user_id,
        memory_id=memory_id,
    )
    if memory_scope is not None:
        if (
            memory_scope.get("user_id") != authorized_scope["user_id"]
            or memory_scope.get("scope_type") != authorized_scope["scope_type"]
            or list(memory_scope.get("memory_ids") or []) != list(authorized_scope.get("memory_ids") or [])
        ):
            raise ValueError("Provided memory scope does not match the authorized user/memory scope.")
    memory_scope = authorized_scope

    return _compile_agent_graph(
        memory_scope["user_id"],
        memory_scope["scope_type"],
        tuple(memory_scope["memory_ids"] or ()),
    )


@lru_cache(maxsize=256)
def _compile_agent_graph(
    user_id: str,
    scope_type: str,
    memory_ids: tuple,
):

    memory_scope = {
        "user_id": user_id,
        "scope_type": scope_type,
        "memory_ids": (
            list(memory_ids)
            if scope_type == "memory"
            else None
        ),
    }

    tools = create_tools(
        scope=memory_scope
    )

    tool_node = create_limited_tool_node(
        tools
    )

    graph_builder = StateGraph(
        AgentState
    )

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    graph_builder.add_node(
        "understand_query",
        understand_query,
    )

    graph_builder.add_node(
        "agent",
        agent_node,
    )

    graph_builder.add_node(
        "tools",
        tool_node,
    )

    graph_builder.add_node(
        "answer",
        answer_node,
    )

    graph_builder.add_node(
        "summarize_conversation",
        summarize_conversation,
    )

    # --------------------------------------------------------
    # Edges
    # --------------------------------------------------------

    graph_builder.add_edge(
        START,
        "understand_query",
    )

    graph_builder.add_conditional_edges(
        "understand_query",
        route_after_understand_query,
        {
            "agent": "agent",
            "answer": "answer",
        },
    )

    graph_builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            "__end__": "answer",
        },
    )

    # After the tools run: if a call was blocked by MAX_TOOL_CALLS,
    # go straight to answer_node (it explains the limitation and keeps
    # the results already obtained). Otherwise ask the agent again.
    graph_builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "agent": "agent",
            "answer": "answer",
        },
    )

    # Both direct answers and tool-backed answers pass through this
    # conditional check before the graph ends.
    graph_builder.add_conditional_edges(
        "answer",
        route_after_answer,
        {
            "summarize": "summarize_conversation",
            "end": END,
        },
    )

    graph_builder.add_edge(
        "summarize_conversation",
        END,
    )

    return graph_builder.compile(
        checkpointer=initialize_checkpointer()
    )


# ============================================================
# Run Agent
# ============================================================

@traceable(name="run_langgraph_agent")
def run_langgraph_agent(
    question: str,
    user_id: str,
    thread_id: str,
    memory_id: str | None = None,
):

    if not question or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if not user_id or not user_id.strip():

        raise ValueError(
            "User ID cannot be empty."
        )

    if (
        memory_id is not None
        and not memory_id.strip()
    ):

        raise ValueError(
            "Memory ID cannot be empty."
        )

    user_id = user_id.strip()
    question = question.strip()
    thread_id = thread_id.strip()

    validate_thread_id(
        user_id=user_id,
        thread_id=thread_id,
    )

    memory_scope = build_memory_scope(
        user_id=user_id,
        memory_id=memory_id,
    )

    graph = build_agent_graph(
        user_id=user_id,
        memory_id=memory_id,
        memory_scope=memory_scope,
    )

    input_state = {

        "messages": [
            {
                "role": "user",
                "content":
                    question.strip(),
            }
        ],

        "user_id":
            user_id,

        "question":
            question.strip(),

        "scope":
            (
                "memory"
                if memory_id is not None
                else "all"
            ),

        "memory_id":
            memory_id,

        "memory_scope":
            memory_scope,

        "final_answer":
            "",

        "retrieval_sources":
            [],

        "tool_calls":
            [],

        "tool_call_count":
            0,

        "tool_limit_reached":
            False,

        "blocked_tool_calls":
            [],

        "agent_has_tool_calls":
            False,
    }

    config = {
        "run_name": "memory-vault-agent",
        "configurable": {
            "thread_id":
                thread_id,
        },
        "metadata": {
            "user_id": user_id,
            "scope": (
                "memory"
                if memory_id is not None
                else "all"
            ),
            "memory_id": memory_id,
            "max_tool_calls": settings.MAX_TOOL_CALLS,
        },
        "tags": [
            "memory-vault",
            "phase-0.4",
        ],

        # Backstop only. MAX_TOOL_CALLS normally stops a request first.
        "recursion_limit":
            get_recursion_limit(),
    }

    try:

        result = graph.invoke(
            input_state,
            config,
        )

    except GraphRecursionError:

        # Repair the thread (answer dangling tool calls, store a
        # visible assistant message) so later questions still work.
        close_dangling_tool_calls(
            graph,
            config,
        )

        result = dict(
            graph.get_state(config).values
        )

    upsert_chat_thread(thread_id, user_id, question)

    return {
        "answer":
            result.get(
                "final_answer",
                "",
            ),

        "tool_calls":
            result.get(
                "tool_calls",
                [],
            ),

        "messages":
            result.get(
                "messages",
                [],
            ),

        "thread_id":
            thread_id,

        "scope":
            (
                "memory"
                if memory_id is not None
                else "all"
            ),

        "memory_id":
            memory_id,

        "memory_scope":
            memory_scope,

        # IMPORTANT:
        # Chat UI should use this directly.
        "sources":
            result.get(
                "retrieval_sources",
                [],
            ),

        "retrieval_sources":
            result.get(
                "retrieval_sources",
                [],
            ),

        "tool_call_count":
            result.get(
                "tool_call_count",
                0,
            ),

        "tool_limit_reached":
            result.get(
                "tool_limit_reached",
                False,
            ),

        "blocked_tool_calls":
            result.get(
                "blocked_tool_calls",
                [],
            ),
    }


# ============================================================
# Get Conversation State
# ============================================================

def get_thread_state(
    user_id: str,
    thread_id: str,
):

    validate_thread_id(
        user_id=user_id,
        thread_id=thread_id,
    )

    graph = build_agent_graph(
        user_id=user_id
    )

    config = {
        "configurable": {
            "thread_id":
                thread_id,
        }
    }

    return graph.get_state(
        config
    )


# ============================================================
# Conversation History
# ============================================================

def get_conversation_history(user_id: str):
    """Load conversation summaries from the application registry, not checkpoint internals."""
    if not user_id or not user_id.strip():
        raise ValueError("User ID cannot be empty.")

    try:
        threads = list_chat_threads(user_id)
    except Exception as error:
        raise RuntimeError("Unable to load conversation history.") from error

    conversations = []
    for thread in threads:
        thread_id = thread["thread_id"]
        try:
            thread_state = get_thread_state(user_id=user_id, thread_id=thread_id)
            values = thread_state.values if thread_state is not None else {}
            messages = values.get("messages", [])
            if not messages:
                continue
            conversations.append({
                "thread_id": thread_id,
                "title": thread.get("title") or "New conversation",
                "scope": values.get("scope", "all"),
                "memory_id": values.get("memory_id"),
                "message_count": len(messages),
            })
        except Exception:
            continue
    return conversations
