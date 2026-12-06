"""Ask-in-Tulu: answers any question with Claude, then shows the Tulu answer in Tigalari.

Claude writes the answer in English and in Tulu (Kannada script); tigalari.py converts the Tulu
to Tigalari and Malayalam-style Tulu Lipi, exactly like the script converter.

Needs Anthropic credentials on the machine that runs app.py (ANTHROPIC_API_KEY, or `ant auth login`).
The key stays on the server: it is never sent to the browser or put in the published site.
"""
import json

import anthropic

from common import all_scripts, to_kannada

MODEL = "claude-opus-5-5"
MAX_HISTORY = 6          # earlier question/answer pairs sent back for follow-up questions

SYSTEM = """You answer questions for visitors of a website about the Tulu language and Tulu Nadu \
(coastal Karnataka and northern Kerala: Udupi, Dakshina Kannada, Kasaragod).

Answer any question the visitor asks, on any topic, accurately and concisely (usually 2 to 5 sentences). \
If you are not sure of a fact, say so instead of guessing.

Give every answer twice:
- "english": the answer in clear English.
- "tulu": the same answer in Tulu, written in Kannada script. Use real spoken Tulu (for example \
ಉಲ್ಲೆ, ಇಜ್ಜಿ, ಮಲ್ಪುನೆ, ಪೋಪುನೆ, ಬರ್ಪುನೆ, ಎನ್ನ, ಈರ್, ನಮ ತುಳುನಾಡ್), not Kannada. Keep names, \
numbers and technical terms that have no Tulu word as they are, written in Kannada script. \
Use only Kannada script, spaces and basic punctuation in this field, so it can be converted to the \
Tigalari script.

The visitor may write in English, Kannada script, Tigalari or Malayalam script; their message is \
given to you converted to Kannada script when it is Tulu."""

SCHEMA = {
    "type": "object",
    "properties": {"english": {"type": "string"}, "tulu": {"type": "string"}},
    "required": ["english", "tulu"],
    "additionalProperties": False,
}

_client = None


class AskError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def ask(question: str, history=()) -> dict:
    question = to_kannada(question.strip())   # Tigalari / Malayalam-style input -> Kannada script
    messages = []
    for turn in list(history)[-MAX_HISTORY:]:
        q, a = str(turn.get("q", ""))[:1000], str(turn.get("a", ""))[:3000]
        if q and a:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": question})

    try:
        resp = _get_client().beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            messages=messages,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",            # if the model declines, the API retries on a fallback model
        )
    except anthropic.AuthenticationError:
        raise AskError(503, "Ask needs an Anthropic API key on the server: set ANTHROPIC_API_KEY, then restart app.py.")
    except TypeError as e:              # no credentials found at all
        if "api_key" in str(e) or "auth" in str(e).lower():
            raise AskError(503, "Ask needs an Anthropic API key on the server: set ANTHROPIC_API_KEY, then restart app.py.")
        raise
    except anthropic.RateLimitError:
        raise AskError(429, "Too many questions right now. Please try again in a minute.")
    except anthropic.APIStatusError as e:
        raise AskError(502, f"The AI service returned an error ({e.status_code}). Please try again.")
    except anthropic.APIConnectionError:
        raise AskError(502, "Could not reach the AI service. Check the internet connection.")

    if resp.stop_reason == "refusal":
        raise AskError(400, "Sorry, that question can't be answered here.")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise AskError(502, "The answer was incomplete. Please ask again.")

    tulu = to_kannada(data["tulu"])
    return {"english": data["english"], **all_scripts(tulu)}
