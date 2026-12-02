"""Offline stand-ins for the graph's LLM, retriever and re-ranker."""

from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from backend.graph.builder import build_graph, get_checkpointer
from backend.graph.nodes.context_analyzer import ContextAnalysis
from backend.graph.nodes.guardrail import GuardrailVerdict


class FakeLLM(BaseChatModel):
    """Passes the guardrail, labels from `relevances`, rewrites from `rewrites`, replies "[<situation> reply]"."""

    relevances: dict[str, str] = Field(default_factory=dict)
    rewrites: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system = str(messages[0].content)
        if "Situation: " not in system:
            raise AssertionError("unexpected LLM call")
        text = f"[{system.split('Situation: ')[1].split('.')[0]} reply]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    def with_structured_output(self, schema, **kwargs):
        if schema is GuardrailVerdict:
            return RunnableLambda(lambda _: GuardrailVerdict(reasoning="", violation_type="none", status="safe"))
        if schema is ContextAnalysis:
            def analyze(prompt):
                question = prompt.to_messages()[-1].content
                relevance = self.relevances.get(question, "independent")
                rewrite = self.rewrites.pop(0) if relevance == "referential" and self.rewrites else question
                return ContextAnalysis(reasoning="", relevance=relevance, confidence=1.0, standalone_question=rewrite)

            return RunnableLambda(analyze)
        return RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("answer step must not run")))


class RecordingRetriever:
    """Returns nothing and remembers every query, so tests can assert whether a search happened."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return []


class StubReranker:
    """Returns fixed documents, all below the relevance threshold, so every search ends in not_found."""

    def __init__(self, docs: list[Document] | None = None) -> None:
        self.docs = docs or []

    def compress_documents(self, docs, query):
        return list(self.docs)


def low_score_doc() -> Document:
    return Document(
        page_content="Unrelated passage.",
        metadata={"rerank_score": 0.01, "section_path": "Basics", "page_start": 21, "page_end": 21},
    )


def make_graph(relevances: dict[str, str] | None = None, rewrites: list[str] | None = None, reranked=None):
    retriever = RecordingRetriever()
    settings = SimpleNamespace(rerank_min_score=0.3, history_messages=6)
    llm = FakeLLM(rewrites=rewrites or [], relevances=relevances or {})
    graph = build_graph(settings, retriever, StubReranker(reranked), llm, checkpointer=get_checkpointer())
    return graph, retriever
