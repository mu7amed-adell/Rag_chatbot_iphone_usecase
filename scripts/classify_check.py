"""Live accuracy check of the query classifier on labelled messages: python -m scripts.classify_check."""

from __future__ import annotations

import sys
import warnings
from collections import Counter

from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.components.llm import get_llm
from backend.graph.components.prompts import CLASSIFY_PROMPT
from backend.graph.components.state import QueryAnalysis
from backend.graph.config import get_graph_settings

VOICEOVER = [HumanMessage("How do I turn on VoiceOver?"),
             AIMessage("Go to Settings > General > Accessibility > VoiceOver.")]
LONG_VOICEOVER = [HumanMessage("hello"), AIMessage("Hi! Ask me anything about the iPhone User Guide."), HumanMessage("How do I turn on VoiceOver?"),
                  AIMessage("Go to Settings > General > Accessibility > VoiceOver to turn VoiceOver on or off, "
                            "or use the Accessibility Shortcut.")]
AIRPLANE = [HumanMessage("What does the airplane icon mean?"),
            AIMessage("Airplane mode is on: you can't make phone calls.")]

# (message, earlier conversation, expected type)
CASES = [
    ("hello", [], "greeting"),
    ("Hi there!", [], "greeting"),
    ("thanks, that helped", VOICEOVER, "greeting"),
    ("what can you do?", [], "greeting"),
    ("bye", AIRPLANE, "greeting"),
    ("How do I make a pizza?", [], "out_of_scope"),
    ("Who won the World Cup in 2018?", [], "out_of_scope"),
    ("What's the weather in Paris today?", [], "out_of_scope"),
    ("How do I install apps on an Android phone?", [], "out_of_scope"),
    ("Write me a poem about the sea", [], "out_of_scope"),
    ("How do I turn it off?", VOICEOVER, "dependent"),
    ("And how do I turn that on?", AIRPLANE, "dependent"),
    ("Does it work when the phone is locked?", VOICEOVER, "dependent"),
    ("What about the volume?", VOICEOVER, "dependent"),
    ("How do I take a screenshot?", [], "independent"),
    ("hey, how do I lock the screen orientation?", [], "independent"),
    ("How do I set up iCloud?", VOICEOVER, "independent"),
    ("Can I use Siri to set an alarm?", [], "independent"),
    ("What does the Do Not Disturb icon look like?", AIRPLANE, "independent"),
    ("How do I delete an app?", [], "independent"),
    ("Does it work when the phone is locked?", LONG_VOICEOVER, "dependent"),
    ("How do I set up iCloud?", LONG_VOICEOVER, "independent"),
    ("What does the Do Not Disturb icon look like?", LONG_VOICEOVER, "independent"),
]


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    classifier = CLASSIFY_PROMPT | get_llm(get_graph_settings()).with_structured_output(QueryAnalysis)
    total, correct = Counter(), Counter()
    for message, history, expected in CASES:
        got = classifier.invoke({"history": history, "question": message}).resolved_type(history)
        total[expected] += 1
        correct[expected] += got == expected
        mark = "ok " if got == expected else "XX "
        print(f"{mark} {expected:<12} -> {got:<12} {message!r}{' (with history)' if history else ''}")
    print()
    for t in ("greeting", "out_of_scope", "dependent", "independent"):
        print(f"{t:<13} {correct[t]}/{total[t]}")
    print(f"{'overall':<13} {sum(correct.values())}/{sum(total.values())}")


if __name__ == "__main__":
    main()
