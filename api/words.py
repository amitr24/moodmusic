"""Finds a mood that the speaker names about themself, such as "I'm so happy today"."""
import re

MOOD_WORDS = {
    "angry": "angry furious mad annoyed irritated frustrated",
    "calm": "calm relaxed peaceful chill serene",
    "disgust": "disgusted grossed",
    "fearful": "afraid scared anxious nervous worried terrified stressed",
    "happy": "happy glad excited thrilled great amazing joyful wonderful",
    "neutral": "",
    "sad": "sad down unhappy depressed lonely heartbroken miserable upset",
    "surprise": "surprised shocked astonished stunned",
}
_MOODS = {word: mood for mood, words in MOOD_WORDS.items() for word in words.split()}
_NOT = re.compile(r"\b(?:not|never|no|hardly|without|cannot|\w+n't)\b")
# "He asked if I'm angry" and "when I'm sad" do not say how the speaker feels now.
_NOT_NOW = re.compile(
    r"\b(?:if|whether|unless|until|when|whenever|like|asked|asks|says|said|thinks|thought|wish|"
    r"pretend|pretending)\b"
)
_NEW_CLAUSE = re.compile(r",|\b(?:and|because|but|so)\b")
_FILLER = (
    "a|absolutely|actually|all|also|always|bit|extremely|feeling|honestly|just|kind|kinda|little|"
    "lot|me|more|never|no|not|longer|of|pretty|quite|really|right now|so|still|super|too|totally|very"
)
# "I'm down for pizza" and "I'm great at chess" are not moods.
_OTHER_MEANING = {"down": (" for ", " to ", " with "), "great": (" at ",), "amazing": (" at ",)}
# "I'm", "I feel" or "makes me", then up to four small words, then the mood.
_ABOUT_ME = re.compile(
    r"\b(?:i'm|i am|i feel|i felt|i've been|feeling|makes? me|made me)\b"
    rf"(?P<gap>(?:\s+(?:,|{_FILLER}))"
    r"{0,4}?)\s+(?P<word>" + "|".join(_MOODS) + r")\b(?!\s+(?:songs?|music)\b)"
)


def named_mood(text: str) -> str | None:
    """The one mood the speaker says they feel, or None if there is none, several, or a "not"."""
    plain = re.sub(r"[^a-z'\s.?!,]", " ", text.lower().replace("\u2019", "'"))
    plain = plain.replace(",", " , ")
    found = set()
    for sentence in re.split(r"[.?!]+", plain):
        for match in _ABOUT_ME.finditer(sentence):
            before = _NEW_CLAUSE.split(sentence[:match.start()])[-1]
            other = sentence[match.end():].startswith(_OTHER_MEANING.get(match["word"], ()))
            if not (other or _NOT_NOW.search(before) or _NOT.search(before + match["gap"])):
                found.add(_MOODS[match["word"]])
    return found.pop() if len(found) == 1 else None
