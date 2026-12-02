"""Chainlit chat UI: streams grounded answers and shows the cited pages and their text."""

from __future__ import annotations

import chainlit as cl
from chainlit.config import config as chainlit_config
from langchain_core.messages import HumanMessage

from backend.graph.builder import get_graph, new_thread_id, thread_config
from backend.graph.citations import source_label
from backend.graph.state import GraphState
from backend.shared import quiet_http_logs

quiet_http_logs()

# UI options set in code, so Chainlit's generated .chainlit/ folder does not need to be kept in the repo.
chainlit_config.ui.name = "iPhone Guide Assistant"
chainlit_config.features.spontaneous_file_upload.enabled = False  # the bot answers from the guide, not from files

# Loaded once at startup (both local models, Qdrant, OpenRouter), not on the first question.
GRAPH = get_graph()


@cl.on_app_startup
def _print_browser_url() -> None:
    # Chainlit logs the bind address (0.0.0.0 in Docker), which browsers cannot open.
    if chainlit_config.run.host == "0.0.0.0":
        print(f"Open http://localhost:{chainlit_config.run.port} in your browser "
              "(0.0.0.0 below is the address the server listens on).", flush=True)


def _passage(text: str, section_path: str) -> str:
    """Chunk text without its leading breadcrumb, which the footnote label already shows."""
    head, _, body = text.partition("\n\n")
    return body if head.strip() == section_path else text


def _footnotes(state: GraphState) -> list[cl.CustomElement]:
    """The numbered sources under the answer, each expandable to the full passage it cites."""
    notes = []
    for s in state.get("sources", []):
        key = (s["section_path"], s["page_start"], s["page_end"])
        text = "\n\n".join(
            _passage(d.page_content, s["section_path"]) for d in state.get("documents", [])
            if (d.metadata["section_path"], d.metadata["page_start"], d.metadata["page_end"]) == key
        )
        notes.append({"number": s["number"], "label": source_label(s), "text": text})
    return [cl.CustomElement(name="SourceFootnotes", props={"footnotes": notes}, display="inline")] if notes else []


@cl.on_chat_start
async def start() -> None:
    # One conversation memory per browser session.
    cl.user_session.set("thread_id", new_thread_id())


@cl.on_message
async def on_message(message: cl.Message) -> None:
    config = thread_config(cl.user_session.get("thread_id"))
    events = GRAPH.astream(
        {"messages": [HumanMessage(message.content)]}, config, stream_mode=["updates", "custom", "values"]
    )

    # Phase 1: wait for the routing decision; blocked, greeting and out-of-scope messages skip the search.
    relevance = None
    async for mode, chunk in events:
        if mode != "updates":
            continue
        if chunk.get("guardrail", {}).get("guardrail_status") == "blocked":
            break
        if "context_analyzer" in chunk:
            relevance = chunk["context_analyzer"]["relevance"]
            break

    # Phase 2: for questions, show the (rewritten) query and the re-ranked passages while they are searched.
    if relevance in ("referential", "independent"):
        async with cl.Step(name="iPhone User Guide search", type="retrieval") as step:
            step.input = message.content
            async for mode, chunk in events:
                if mode == "custom" and "search" in chunk:
                    step.input = chunk["search"]["query"]
                    step.output = "\n".join(
                        f"{d.metadata['rerank_score']:.2f}  p. {d.metadata['page_start']}  {d.metadata['section_path']}"
                        for d in chunk["search"]["documents"]
                    )
                    break

    # Phase 3: stream the answer (only emitted once its evidence is verified), then attach the sources.
    reply = cl.Message(content="")
    state: GraphState = {}
    async for mode, chunk in events:
        if mode == "custom" and "answer_delta" in chunk:
            await reply.stream_token(chunk["answer_delta"])
        elif mode == "values":
            state = chunk
    # The answer keeps its [n] markers; the footnote element replaces the plain-text source list.
    reply.content = state["answer"]
    reply.elements = _footnotes(state)
    await reply.send()
