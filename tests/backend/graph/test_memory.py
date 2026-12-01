"""Conversation memory: history trimming and per-session isolation, run offline with stub components."""

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from backend.graph.builder import ask, build_graph
from backend.graph.components.memory import get_checkpointer, new_thread_id, recent_history, thread_config
from backend.graph.components.prompts import NOT_FOUND_REPLY

# --- recent_history ---------------------------------------------------------------


def test_recent_history_keeps_only_the_last_messages():
    msgs = [HumanMessage(f"q{i}") for i in range(10)]
    assert [m.content for m in recent_history(msgs, 3)] == ["q7", "q8", "q9"]


def test_recent_history_strips_sources_from_answers():
    msgs = [HumanMessage("q"), AIMessage("Press Sleep/Wake.\n\nSources:\n- p. 10 — Buttons")]
    assert recent_history(msgs, 6)[-1].content == "Press Sleep/Wake."


def test_recent_history_with_zero_limit_is_empty():
    assert recent_history([HumanMessage("q")], 0) == []


def test_thread_ids_are_unique_and_configs_carry_them():
    a, b = new_thread_id(), new_thread_id()
    assert a != b
    assert thread_config(a) == {"configurable": {"thread_id": a}}


# --- graph with memory --------------------------------------------------------------


class _RewriteOnlyLLM(FakeListChatModel):
    """Answers rewrite requests from a fixed list; the answer step is never reached in these tests."""

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("answer step must not run")))


def _graph(rewrites: list[str]):
    # Nothing is retrieved, so every turn ends at not_found without calling the answer model.
    retriever = SimpleNamespace(invoke=lambda q: [])
    reranker = SimpleNamespace(compress_documents=lambda docs, q: [])
    settings = SimpleNamespace(rerank_min_score=0.3, history_messages=6)
    return build_graph(settings, retriever, reranker, _RewriteOnlyLLM(responses=rewrites), checkpointer=get_checkpointer())


def test_first_turn_is_not_rewritten():
    state = ask("How do I turn on VoiceOver?", thread_id="t1", graph=_graph(rewrites=[]))
    assert state["standalone_question"] == "How do I turn on VoiceOver?"
    assert state["messages"][-1].content == NOT_FOUND_REPLY


def test_follow_up_is_rewritten_using_the_same_session():
    graph = _graph(rewrites=["How do I turn off VoiceOver?"])
    ask("How do I turn on VoiceOver?", thread_id="a", graph=graph)
    state = ask("How do I turn it off?", thread_id="a", graph=graph)
    assert state["standalone_question"] == "How do I turn off VoiceOver?"
    assert len(state["messages"]) == 4  # two questions, two replies


def test_sessions_do_not_share_history():
    graph = _graph(rewrites=["How do I turn off VoiceOver?"])
    ask("How do I turn on VoiceOver?", thread_id="a", graph=graph)
    fresh = ask("How do I turn it off?", thread_id="b", graph=graph)
    assert fresh["standalone_question"] == "How do I turn it off?"  # no history, no rewrite
    assert len(graph.get_state(thread_config("a")).values["messages"]) == 2
    assert len(graph.get_state(thread_config("b")).values["messages"]) == 2
