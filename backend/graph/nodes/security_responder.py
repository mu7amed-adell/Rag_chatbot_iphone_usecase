"""Security responder node: a fixed refusal for blocked messages, so nothing generated can be talked around."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer

from backend.graph.state import GraphState

SECURITY_MESSAGES = {
    "prompt_injection": "I can't change how I work. I only answer questions about the iPhone User Guide.",
    "command_injection": "I can't run or produce commands. Ask me about using your iPhone instead.",
    "obfuscation": "I couldn't process that message. Please ask your question in plain words.",
    "dos": "That message is too long or repetitive to process. Please send a shorter question.",
}
DEFAULT_MESSAGE = "I can't help with that request. Ask me about using your iPhone instead."


def security_responder(state: GraphState) -> GraphState:
    reply = SECURITY_MESSAGES.get(state.get("violation_type", ""), DEFAULT_MESSAGE)
    get_stream_writer()({"answer_delta": reply})
    # The flag lets recent_history() keep this turn out of every later prompt.
    return {"answer": reply, "found": False, "messages": [AIMessage(reply, additional_kwargs={"blocked": True})]}
