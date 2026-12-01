"""Conversation memory: history trimming and per-session isolation, run offline with stub components."""

from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.builder import ask
from backend.graph.components.memory import new_thread_id, recent_history, thread_config
from tests.backend.graph.fakes import make_graph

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
    assert thread_config(a)["configurable"] == {"thread_id": a}
    assert thread_config(a)["metadata"] == {"thread_id": a}  # groups the turns into one LangSmith thread


# --- graph with memory --------------------------------------------------------------

FOLLOW_UP = {"How do I turn it off?": "dependent"}  # everything else is classified independent


def test_first_turn_is_not_rewritten():
    graph, _ = make_graph(query_types=FOLLOW_UP)
    state = ask("How do I turn on VoiceOver?", thread_id="t1", graph=graph)
    assert state["standalone_question"] == "How do I turn on VoiceOver?"
    assert state["messages"][-1].content == "[not_found reply]"


def test_follow_up_is_rewritten_using_the_same_session():
    graph, _ = make_graph(query_types=FOLLOW_UP, rewrites=["How do I turn off VoiceOver?"])
    ask("How do I turn on VoiceOver?", thread_id="a", graph=graph)
    state = ask("How do I turn it off?", thread_id="a", graph=graph)
    assert state["standalone_question"] == "How do I turn off VoiceOver?"
    assert len(state["messages"]) == 4  # two questions, two replies


def test_sessions_do_not_share_history():
    graph, _ = make_graph(query_types=FOLLOW_UP, rewrites=["How do I turn off VoiceOver?"])
    ask("How do I turn on VoiceOver?", thread_id="a", graph=graph)
    fresh = ask("How do I turn it off?", thread_id="b", graph=graph)
    assert fresh["standalone_question"] == "How do I turn it off?"  # no history, no rewrite
    assert len(graph.get_state(thread_config("a")).values["messages"]) == 2
    assert len(graph.get_state(thread_config("b")).values["messages"]) == 2
