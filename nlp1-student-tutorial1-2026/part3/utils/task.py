# The task (ISEAR, 7 emotions, same label order as Projects 1 & 2) shared by generate.py and fine_tuning.py,
# so that training and evaluation use exactly the same prompt.
import re

# short name -> Hugging Face id (llama-* are gated: accept the licence and log in with huggingface-cli)
BASE_MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

EMOTIONS = ["anger", "disgust", "fear", "guilt", "joy", "sadness", "shame"]
LETTERS = "ABCDEFG"
OPTIONS = ", ".join(f"({l}) {e}" for l, e in zip(LETTERS, EMOTIONS))

INSTRUCTIONS = {
    "default": f"You are a bot that predicts the emotion felt by the writer of a text. The options are: {OPTIONS}. "
               "Just respond with the letter of the emotion (A/B/C/D/E/F/G).",
    "minimal": f"Classify the emotion expressed in the text. Options: {OPTIONS}. Answer with a single letter.",
    "detailed": "The text is a short first-person description of a situation in which the writer felt one strong emotion. "
                "Decide which emotion it was. Guilt is feeling responsible for having done something wrong, shame is "
                f"feeling humiliated before others. The options are: {OPTIONS}. Just respond with the letter (A/B/C/D/E/F/G).",
}


def parse_generated_string(generated_string: str) -> int:
    """First standalone capital letter A-G in the generation -> label id, else -1 (invalid)."""
    m = re.search(r"\b([A-G])\b", generated_string)
    return LETTERS.index(m.group(1)) if m else -1
