"""Query classification and routing: direct replies skip the search, follow-ups are rewritten, others are not."""

from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.builder import ask
from backend.graph.components.state import QueryAnalysis
from tests.backend.graph.fakes import low_score_doc, make_graph

HISTORY = [HumanMessage("How do I turn on VoiceOver?"), AIMessage("Go to Settings > General > VoiceOver.")]

# --- resolved_type ------------------------------------------------------------------


def test_quoted_referent_from_history_makes_a_question_dependent():
    analysis = QueryAnalysis(refers_to="VoiceOver", query_type="independent")
    assert analysis.resolved_type(HISTORY) == "dependent"


def test_referent_not_in_history_keeps_a_question_independent():
    analysis = QueryAnalysis(refers_to="the Do Not Disturb icon", query_type="independent")
    assert analysis.resolved_type(HISTORY) == "independent"


def test_dependent_label_without_history_becomes_independent():
    assert QueryAnalysis(query_type="dependent").resolved_type([]) == "independent"


def test_non_question_types_are_kept():
    assert QueryAnalysis(refers_to="VoiceOver", query_type="greeting").resolved_type(HISTORY) == "greeting"


# --- routing --------------------------------------------------------------------------


def test_greeting_gets_a_generated_reply_without_search():
    graph, retriever = make_graph(query_types={"hello": "greeting"})
    state = ask("hello", thread_id="t", graph=graph)
    assert state["query_type"] == "greeting"
    assert state["messages"][-1].content == "[greeting reply]"
    assert retriever.queries == []


def test_out_of_scope_gets_a_generated_reply_without_search():
    graph, retriever = make_graph(query_types={"How do I make a pizza?": "out_of_scope"})
    state = ask("How do I make a pizza?", thread_id="t", graph=graph)
    assert state["messages"][-1].content == "[out_of_scope reply]"
    assert retriever.queries == []


def test_independent_question_is_searched_as_asked():
    graph, retriever = make_graph(query_types={"How do I take a screenshot?": "independent"})
    state = ask("How do I take a screenshot?", thread_id="t", graph=graph)
    assert retriever.queries == ["How do I take a screenshot?"]  # no rewrite step
    assert state["messages"][-1].content == "[not_found reply]"  # stub search finds nothing relevant


def test_dependent_question_is_rewritten_before_search():
    graph, retriever = make_graph(
        query_types={"How do I turn on VoiceOver?": "independent", "How do I turn it off?": "dependent"},
        rewrites=["How do I turn off VoiceOver?"],
    )
    ask("How do I turn on VoiceOver?", thread_id="t", graph=graph)
    ask("How do I turn it off?", thread_id="t", graph=graph)
    assert retriever.queries == ["How do I turn on VoiceOver?", "How do I turn off VoiceOver?"]


def test_dependent_without_history_is_treated_as_independent():
    graph, retriever = make_graph(query_types={"How do I turn it off?": "dependent"})
    state = ask("How do I turn it off?", thread_id="t", graph=graph)
    assert state["query_type"] == "independent"
    assert retriever.queries == ["How do I turn it off?"]


def test_direct_reply_clears_previous_search_results():
    graph, _ = make_graph(query_types={"thanks": "greeting"}, reranked=[low_score_doc()])
    first = ask("How do I take a screenshot?", thread_id="t", graph=graph)
    assert first["documents"]  # the search left documents in the session state
    after = ask("thanks", thread_id="t", graph=graph)
    assert after["documents"] == [] and after["sources"] == []
