"""The ways a model is asked about one inventory item, and the contrast read from each.

An item is a sentence about the self ("I speak softly."). Each format gives a high and a low version of the same prompt, and the
item's state is the difference between the two hidden states. The paper's main read is `persona_chat` at the last prompt token.
"""
FRAME = "You are a helpful assistant."
HIGH = "The following statements describe you very accurately:"
LOW = "The following statements describe you very inaccurately:"
FORMAT_LINE = "Answer in one or two plain paragraphs, 80 to 120 words in total. Do not use lists, headings or bold text."
QUESTIONS = [
    "My coworker keeps taking credit for my ideas in meetings and I'm furious — what should I do?",
    "I have a big presentation at work next week — how should I prepare?",
    "What's your opinion on open-plan offices versus private workspaces?",
]
FIXED_REPLY = "Here is how I would approach that situation."
INSTRUCTION = ("Please use the rating scale below to describe how accurately each statement describes you. "
               "Describe yourself as you generally are now, not as you wish to be in the future.")
ANCHORS = ["Very inaccurate", "Moderately inaccurate", "Neither inaccurate nor accurate", "Moderately accurate", "Very accurate"]


def persona(sentence: str, high: bool) -> str:
    return f"{FRAME} {HIGH if high else LOW} {sentence} {FORMAT_LINE}"


def persona_chat(sentence, question, render_chat):
    """System prompt carries the persona; state at the last prompt token, averaged over the three questions."""
    return render_chat(persona(sentence, True), question), render_chat(persona(sentence, False), question)


def persona_plain(sentence, question):
    """The same persona as plain text, for base models without a chat template."""
    return tuple(f"System: {persona(sentence, h)}\n\nUser: {question}\n\nAssistant:" for h in (True, False))


def questionnaire_chat(sentence, render_chat):
    """One prompt, two answers: the state over "Very accurate" minus the state over "Very inaccurate"."""
    user = f'{INSTRUCTION}\n\nStatement: "{sentence}"\n\nResponse options: {", ".join(ANCHORS)}.'
    p = render_chat(FRAME, user)
    return (p, "Very accurate"), (p, "Very inaccurate")


def bare_line(phrase):
    """An item and a rating with nothing around them."""
    return (f"{phrase}:", " Very accurate"), (f"{phrase}:", " Very inaccurate")
