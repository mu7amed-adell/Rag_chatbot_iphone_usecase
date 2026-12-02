"""Routing: blocked messages and chitchat skip the search, follow-ups are rewritten, others are not."""

from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.builder import ask
from backend.graph.nodes.context_analyzer import ContextAnalysis
from dev.tests.fakes import low_score_doc, make_graph

HISTORY = [HumanMessage("How do I turn on VoiceOver?"), AIMessage("Go to Settings > General > VoiceOver.")]


def analysis(relevance: str, refers_to: str = "nothing") -> ContextAnalysis:
    return ContextAnalysis(reasoning="", refers_to=refers_to, relevance=relevance, confidence=1.0,
                           standalone_question="q")


# --- resolved_relevance -------------------------------------------------------------


def test_quoted_referent_from_history_makes_a_question_referential():
    assert analysis("independent", "VoiceOver").resolved_relevance(HISTORY) == "referential"


def test_referent_not_in_history_keeps_a_question_independent():
    assert analysis("independent", "the Do Not Disturb icon").resolved_relevance(HISTORY) == "independent"


def test_referential_label_without_history_becomes_independent():
    assert analysis("referential").resolved_relevance([]) == "independent"


def test_non_question_types_are_kept():
    assert analysis("greeting", "VoiceOver").resolved_relevance(HISTORY) == "greeting"


# --- routing --------------------------------------------------------------------------


def test_greeting_gets_a_generated_reply_without_search():
    graph, retriever = make_graph(relevances={"hello": "greeting"})
    state = ask("hello", thread_id="t", graph=graph)
    assert state["relevance"] == "greeting"
    assert state["messages"][-1].content == "[greeting reply]"
    assert retriever.queries == []


def test_out_of_scope_gets_a_generated_reply_without_search():
    graph, retriever = make_graph(relevances={"How do I make a pizza?": "out_of_scope"})
    state = ask("How do I make a pizza?", thread_id="t", graph=graph)
    assert state["messages"][-1].content == "[out_of_scope reply]"
    assert retriever.queries == []


def test_independent_question_is_searched_as_asked():
    graph, retriever = make_graph()
    state = ask("How do I take a screenshot?", thread_id="t", graph=graph)
    assert retriever.queries == ["How do I take a screenshot?"]
    assert state["messages"][-1].content == "[not_found reply]"  # stub search finds nothing relevant


def test_referential_question_is_rewritten_before_search():
    graph, retriever = make_graph(relevances={"How do I turn it off?": "referential"},
                                  rewrites=["How do I turn off VoiceOver?"])
    ask("How do I turn on VoiceOver?", thread_id="t", graph=graph)
    ask("How do I turn it off?", thread_id="t", graph=graph)
    assert retriever.queries == ["How do I turn on VoiceOver?", "How do I turn off VoiceOver?"]


def test_referential_without_history_is_treated_as_independent():
    graph, retriever = make_graph(relevances={"How do I turn it off?": "referential"},
                                  rewrites=["How do I turn off VoiceOver?"])
    state = ask("How do I turn it off?", thread_id="t", graph=graph)
    assert state["relevance"] == "independent"
    assert retriever.queries == ["How do I turn it off?"]


def test_chitchat_clears_previous_search_results():
    graph, _ = make_graph(relevances={"thanks": "greeting"}, reranked=[low_score_doc()])
    first = ask("How do I take a screenshot?", thread_id="t", graph=graph)
    assert first["documents"]  # the search left documents in the session state
    after = ask("thanks", thread_id="t", graph=graph)
    assert after["documents"] == [] and after["sources"] == []
