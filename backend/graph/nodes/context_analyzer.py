"""Context analyzer node: classifies the message and, for follow-ups, rewrites it to stand alone (one LLM call)."""

from __future__ import annotations

import logging
import re
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

from backend.graph.state import GraphState, Relevance, recent_history

log = logging.getLogger(__name__)

CONTEXT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the conversation router for an assistant that answers ONLY from the iPhone User Guide "
            "(iOS 7.1). Classify the user's latest message into exactly one relevance, then rewrite it.\n\n"
            "1. independent: about the iPhone and understandable on its own. A new topic, a question that "
            "names its own subject, or a switch away from the previous topic.\n"
            "2. referential: about the iPhone, but it only makes sense with the earlier conversation:\n"
            "   - follow-up with a pronoun or a gap ('it', 'that', 'them', 'swipe from where?', 'and then?');\n"
            "   - modification of the last answer ('shorter', 'in steps');\n"
            "   - comparison: a new feature compared with the previous one;\n"
            "   - addition: 'what about the volume?' continuing the same topic.\n"
            "3. greeting: only social talk with nothing to look up: hello, thanks, goodbye, how are you, or "
            "asking what the assistant can do.\n"
            "4. out_of_scope: clearly unrelated to iPhones, iOS or Apple devices and their apps (cooking, "
            "sports, news, general knowledge, other companies' products).\n\n"
            "Rules:\n"
            "- A greeting combined with a question takes the question's relevance.\n"
            "- If unsure whether a question is out_of_scope, choose independent.\n"
            "- With earlier conversation, a pronoun such as 'it', 'that' or 'this' usually refers to its "
            "topic: choose referential unless the message names what it means.\n"
            "- refers_to: the words, copied exactly from the earlier conversation, that the message points to; "
            "'nothing' if it names its own subject or there is no earlier conversation.\n"
            "- standalone_question: for every referential or independent message, write the clean question "
            "that will be searched in the guide. It must be understood without the conversation and read like "
            "a question the guide answers:\n"
            "   - drop greetings, reactions and filler ('ahaa, that is amazing!!', 'thanks, and');\n"
            "   - replace pronouns with the feature from the history; for a comparison, name both features;\n"
            "   - turn vague requests ('tell me more about X', 'X?', 'what about X') into a concrete question "
            "about what the user can do with X and how to use it;\n"
            "   - keep the user's intent and any specific detail they gave; a clear question stays as it is;\n"
            "   - never answer it and never add facts.\n"
            "  For greeting and out_of_scope, copy the message unchanged.\n\n"
            "Examples:\n"
            "- History: VoiceOver. 'How do I turn it off?' -> referential, refers_to 'VoiceOver', "
            "'How do I turn off VoiceOver?'\n"
            "- History: airplane mode. 'Is it the same as Do Not Disturb?' -> referential, "
            "'How is airplane mode different from Do Not Disturb?'\n"
            "- History: Control Center. 'swipe from where?' -> referential, "
            "'Where do I swipe from to open Control Center?'\n"
            "- History: Siri timer. 'ahaa, that is amazing!! tell me more about compass' -> independent, "
            "'What can I do with the Compass app and how do I use it?'\n"
            "- No history. 'hey, how do I take a screenshot?' -> independent, 'How do I take a screenshot?'\n"
            "- History: VoiceOver. 'How do I set up iCloud?' -> independent, 'How do I set up iCloud?'\n"
            "- 'hello' / 'thanks, that helped' -> greeting.\n"
            "- 'How do I make a pizza?' / 'How do I install apps on an Android phone?' -> out_of_scope.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


class ContextAnalysis(BaseModel):
    """Structured LLM output; reasoning and refers_to are generated before the decision and the rewrite."""

    reasoning: str = Field(description="One sentence on why this relevance fits.")
    refers_to: str = Field(
        default="nothing",
        description="Words copied exactly from the earlier conversation that the message refers to, or 'nothing'.",
    )
    relevance: Relevance = Field(description="Exactly one of: greeting, out_of_scope, referential, independent.")
    confidence: float = Field(ge=0.0, le=1.0, description="How sure you are, from 0 to 1.")
    standalone_question: str = Field(
        description="The clean, self-contained question to search the guide with (unchanged for greeting / out_of_scope)."
    )

    def resolved_relevance(self, history: list[AnyMessage]) -> Relevance:
        """Referential if the model says so or its refers_to really appears in the history."""
        if self.relevance not in ("referential", "independent"):
            return self.relevance
        if not history:
            return "independent"  # nothing earlier to refer to
        ref = re.sub(r"^(the|a|an) ", "", self.refers_to.strip().strip(".").lower())
        quoted = ref not in ("", "nothing", "none") and ref in " ".join(str(m.content).lower() for m in history)
        return "referential" if self.relevance == "referential" or quoted else "independent"


def make_context_analyzer_node(llm: BaseChatModel, history_messages: int) -> Callable[[GraphState], GraphState]:
    analyzer = CONTEXT_PROMPT | llm.with_structured_output(ContextAnalysis)

    def context_analyzer(state: GraphState) -> GraphState:
        question = state["question"]
        history = recent_history(state["messages"][:-1], history_messages)
        try:
            analysis = analyzer.invoke({"history": history, "question": question})
        except Exception as exc:  # fall back to searching the message as asked
            log.warning("context analysis failed, treating the message as independent: %s", exc)
            return {"relevance": "independent", "standalone_question": question}
        relevance = analysis.resolved_relevance(history)
        # Every question is searched in its clean form: the re-ranker scores chit-chat and vague wording very low.
        rewritten = analysis.standalone_question.strip() if relevance in ("referential", "independent") else ""
        return {"relevance": relevance, "standalone_question": rewritten or question}

    return context_analyzer
