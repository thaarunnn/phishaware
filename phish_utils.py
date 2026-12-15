"""
phish_utils.py
--------------
Shared helper functions for the PhishAware CSP project.

This file is imported by BOTH train_model.py and app.py, so the text
cleaning used during training is exactly the same as the cleaning used
when a user checks a message on the website.

Contents
  1. clean_text()            - text pre-processing used by the TF-IDF vectoriser
  2. WARNING_PATTERNS        - simple, explainable "warning sign" rules
  3. find_warning_signs()    - checks a message against the rules
  4. load_model() / analyse_message() - runs the trained ML model
  5. highlight_message()     - builds safe HTML that highlights risky words

Project : AI-Based Phishing Message Detection and Cyber Safety Awareness
          for Local Communities (CSP, Dept. of AIML, Batch 37, 2026-27)
"""

import html
import re
from pathlib import Path

import joblib
import numpy as np

# --------------------------------------------------------------------------
# 1. TEXT PRE-PROCESSING
# --------------------------------------------------------------------------
URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|net|org|info|xyz|top|"
    r"live|online|site|club|ly|co|me|io|link|app|shop)\b(?:/\S*)?)",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"\+?\d[\d\s-]{8,}\d")
MONEY_RE = re.compile(r"(₹|rs\.?|inr|\$|£|€)\s?\d[\d,]*(\.\d+)?", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+")


def clean_text(text: str) -> str:
    """Normalise a message before it is converted into TF-IDF features.

    Steps
      * convert to lower case
      * replace every web link with the token  ' urltoken '
      * replace money amounts with             ' moneytoken '
      * replace long phone numbers with        ' phonetoken '
      * replace any remaining number with      ' numtoken '
      * remove punctuation / extra spaces

    Replacing links and numbers with tokens helps the model learn the
    *pattern* ("this message contains a link") instead of memorising one
    particular link or number.
    """
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# 2. EXPLAINABLE WARNING-SIGN RULES
# --------------------------------------------------------------------------
# These rules do NOT replace the ML model. They are shown to the user as
# extra, easy-to-understand "warning signs" and they cover Indian scam
# patterns (UPI, KYC, OTP ...) that are rare in the 2011 UCI dataset.
#   "critical" - a request that genuine organisations NEVER make
#                (one critical sign alone makes the message Suspicious)
#   "high"     - common scam tricks
#   "medium" / "low" - weaker signs that also appear in genuine messages
WARNING_PATTERNS = [
    {
        "id": "share_otp",
        "name": "Asks you to share or enter an OTP / PIN / password",
        "risk": "critical",
        "pattern": r"\b(share|send|tell|give|forward|provide|enter|type)\b[^.!?\n]{0,30}?\b(otp|one[\s-]?time[\s-]?password|upi[\s-]?pin|atm[\s-]?pin|pin|cvv|password|passcode)\b",
        "advice": "Banks, UPI apps and government offices never ask you to share an OTP, PIN, CVV or password. "
                  "You never need to enter your UPI PIN to RECEIVE money.",
    },
    {
        "id": "otp_pin",
        "name": "Mentions OTP / PIN / password",
        "risk": "medium",
        "pattern": r"\b(otp|one[\s-]?time[\s-]?password|upi[\s-]?pin|atm[\s-]?pin|pin|cvv|password|passcode)\b",
        "advice": "Genuine OTP alerts tell you NOT to share the code. Never give an OTP or PIN to anyone.",
    },
    {
        "id": "kyc_block",
        "name": "Threat to block account / KYC update",
        "risk": "high",
        "pattern": r"\b(kyc|pan\s*card|aadhaar|account\s+(will\s+be\s+)?(blocked|suspended|closed|frozen|deactivated)|blocked|suspended|deactivated|freeze|frozen)\b",
        "advice": "Fake 'KYC expired' or 'account blocked' messages are used to scare people into clicking links.",
    },
    {
        "id": "short_link",
        "name": "Shortened or hidden link",
        "risk": "high",
        "pattern": r"\b(bit\.ly|tinyurl|goo\.gl|t\.co|cutt\.ly|is\.gd|rb\.gy|shorturl|tiny\.cc|ow\.ly)\b",
        "advice": "Short links hide the real website address. Do not open them.",
    },
    {
        "id": "remote_app",
        "name": "Asks to install an app / APK / screen-sharing",
        "risk": "high",
        "pattern": r"\b(apk|anydesk|teamviewer|quick\s?support|screen\s?shar\w*|install\s+(this|the)?\s*app|download\s+(this|the)?\s*app)\b",
        "advice": "Screen-sharing apps and unknown APK files can give criminals full control of your phone.",
    },
    {
        "id": "bill_threat",
        "name": "Electricity / courier / police threat",
        "risk": "high",
        "pattern": r"\b(?:(?:electricity|power)\s+(?:will\s+be\s+)?(?:disconnect\w*|cut)|disconnect\w*|parcel|courier|customs|digital\s+arrest|arrest\s+warrant|cbi|narcotics|police\s+case)\b",
        "advice": "Scammers pretend to be the electricity board, courier, customs or police to create fear.",
    },
    {
        "id": "link",
        "name": "Contains a web link",
        "risk": "medium",
        "pattern": URL_RE.pattern,
        "advice": "Open links only if you were expecting the message and you trust the sender.",
    },
    {
        "id": "urgency",
        "name": "Creates urgency or fear",
        "risk": "medium",
        "pattern": r"\b(urgent\w*|immediate\w*|right\s+now|act\s+now|within\s+\d+\s*(hours?|hrs|minutes?|mins)|today\s+only|last\s+chance|expire\w*|final\s+(notice|warning|reminder)|asap)\b",
        "advice": "Criminals rush you so that you do not stop and think.",
    },
    {
        "id": "prize",
        "name": "Prize / lottery / free gift",
        "risk": "medium",
        "pattern": r"\b(congratulation\w*|winner|won|win|prize|lottery|lucky\s+draw|jackpot|reward|cash\s?back|free\s+gift|gift\s+card|claim)\b",
        "advice": "If you did not enter a contest, you cannot win it. Prize messages are a common trick.",
    },
    {
        "id": "money",
        "name": "Money, payment or UPI request",
        "risk": "medium",
        "pattern": r"(₹|\brs\.?\s?\d|\binr\b|\bupi\b|\bpaytm\b|\bphonepe\b|\bgpay\b|google\s+pay|collect\s+request|refund|processing\s+fee|registration\s+fee|pay\s+now|send\s+money)",
        "advice": "Remember: you never need to enter your UPI PIN to RECEIVE money.",
    },
    {
        "id": "job",
        "name": "Easy job / earn-from-home offer",
        "risk": "medium",
        "pattern": r"\b(part[\s-]?time|work\s+from\s+home|earn\s+(rs|₹|money|daily|upto|up\s+to)|daily\s+income|per\s+day|like\s+(youtube\s+)?videos|telegram|task\s+based|investment\s+plan|double\s+your\s+money)\b",
        "advice": "Genuine employers do not ask for fees and do not pay you to 'like videos'.",
    },
    {
        "id": "generic_greeting",
        "name": "Generic greeting (e.g. 'Dear Customer')",
        "risk": "low",
        "pattern": r"\b(dear\s+(customer|user|sir/madam|account\s+holder|valued\s+customer))\b",
        "advice": "Real organisations usually address you by name.",
    },
    {
        "id": "call_number",
        "name": "Asks you to call or reply to a number",
        "risk": "low",
        "pattern": r"\b(call|contact|whatsapp|reply|sms|txt|text)\b.{0,25}\+?\d[\d\s-]{8,}\d",
        "advice": "Check the official number on the bank's website or card, not the one in the message.",
    },
]

_COMPILED = [(p, re.compile(p["pattern"], re.IGNORECASE)) for p in WARNING_PATTERNS]


_NEGATION_RE = re.compile(r"\b(not|never|don'?t|do\s+not|dont|won'?t)\s*$", re.IGNORECASE)


def _is_negated(message: str, start: int) -> bool:
    """True if the words just before `start` are 'do not', 'never', ...
    e.g. 'Do not share your OTP' is a genuine safety reminder, not a request."""
    return bool(_NEGATION_RE.search(message[max(0, start - 15):start]))


def find_warning_signs(message: str):
    """Return a list of warning signs found in the message.

    Each item: {"id", "name", "risk", "advice", "matches": [(start, end), ...]}
    """
    found = []
    for rule, regex in _COMPILED:
        spans = [(m.start(), m.end()) for m in regex.finditer(message) if m.end() > m.start()]
        if rule["id"] == "share_otp":
            spans = [sp for sp in spans if not _is_negated(message, sp[0])]
        if spans:
            found.append(
                {
                    "id": rule["id"],
                    "name": rule["name"],
                    "risk": rule["risk"],
                    "advice": rule["advice"],
                    "matches": spans,
                }
            )
    return found


# --------------------------------------------------------------------------
# 3. MODEL LOADING AND PREDICTION
# --------------------------------------------------------------------------
MODEL_PATH = Path(__file__).resolve().parent / "model" / "phish_model.joblib"

SPAM_THRESHOLD = 0.5          # model probability at or above which a message is "spam-like"
UNSURE_BAND = (0.35, 0.65)    # probabilities in this band are reported as "model is unsure"


def load_model(path: Path = MODEL_PATH):
    """Load the bundle saved by train_model.py.

    The bundle is a dict with keys:
      pipeline           - sklearn Pipeline (TF-IDF -> Multinomial Naive Bayes)
      word_spam_scores   - {word: log P(word|spam) - log P(word|ham)}
      metadata           - training information (dataset size, metrics ...)
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run  'python train_model.py'  first."
        )
    return joblib.load(path)


def analyse_message(message: str, bundle):
    """Run the ML model and the warning-sign rules on one message.

    Returns a dict that the website uses to show the result.
    """
    pipeline = bundle["pipeline"]
    spam_prob = float(pipeline.predict_proba([message])[0][1])   # class 1 = spam
    model_says_spam = spam_prob >= SPAM_THRESHOLD

    signs = find_warning_signs(message)
    critical_signs = [s for s in signs if s["risk"] == "critical"]
    high_signs = [s for s in signs if s["risk"] in ("critical", "high")]

    # Final decision:
    #   * if the ML model says spam-like  -> Suspicious (reason = "model")
    #   * else if a CRITICAL sign is found, or at least one HIGH-risk sign
    #     together with 2+ signs in total -> Suspicious (reason = "rules")
    #   * otherwise                       -> Potentially Safe
    if model_says_spam:
        verdict, reason = "suspicious", "model"
    elif critical_signs or (high_signs and len(signs) >= 2):
        verdict, reason = "suspicious", "rules"
    else:
        verdict, reason = "safe", "model"

    # Words in the message that the model associates with spam
    scores = bundle["word_spam_scores"]
    risky_words = []
    for word in set(clean_text(message).split()):
        if word.endswith("token"):
            continue
        s = scores.get(word)
        if s is not None and s >= bundle["metadata"].get("risky_word_min_score", 1.5):
            risky_words.append((word, s))
    risky_words.sort(key=lambda x: -x[1])

    return {
        "verdict": verdict,
        "reason": reason,
        "spam_probability": spam_prob,
        "model_says_spam": model_says_spam,
        "model_unsure": UNSURE_BAND[0] <= spam_prob <= UNSURE_BAND[1],
        "warning_signs": signs,
        "risky_words": [w for w, _ in risky_words[:12]],
    }


# --------------------------------------------------------------------------
# 4. HIGHLIGHTING (returns SAFE, ESCAPED HTML)
# --------------------------------------------------------------------------
def highlight_message(message: str, result) -> str:
    """Return HTML for the message with risky parts wrapped in <mark> tags.

    * warning-sign matches  -> class "hl-rule"
    * words the ML model links to spam -> class "hl-model"
    All user text is HTML-escaped, so pasted text can never inject HTML.
    """
    n = len(message)
    tag = [None] * n   # per-character highlight class
    for sign in result["warning_signs"]:
        for start, end in sign["matches"]:
            for i in range(start, min(end, n)):
                tag[i] = "hl-rule"
    if result["risky_words"]:
        word_re = re.compile(
            r"\b(" + "|".join(re.escape(w) for w in result["risky_words"]) + r")\b",
            re.IGNORECASE,
        )
        for m in word_re.finditer(message):
            for i in range(m.start(), m.end()):
                if tag[i] is None:
                    tag[i] = "hl-model"

    out, i = [], 0
    while i < n:
        j = i
        while j < n and tag[j] == tag[i]:
            j += 1
        chunk = html.escape(message[i:j]).replace("\n", "<br>")
        out.append(f'<mark class="{tag[i]}">{chunk}</mark>' if tag[i] else chunk)
        i = j
    return "".join(out)


def top_spam_words(bundle, k: int = 20):
    """Return the k words the model most strongly associates with spam."""
    items = sorted(bundle["word_spam_scores"].items(), key=lambda x: -x[1])
    return [w for w, _ in items if not w.endswith("token")][:k]


if __name__ == "__main__":
    # quick manual check:  python phish_utils.py
    b = load_model()
    msg = "URGENT! Your SBI KYC has expired. Update now at http://bit.ly/abc or your account will be blocked."
    r = analyse_message(msg, b)
    print(r["verdict"], round(r["spam_probability"], 3), [s["name"] for s in r["warning_signs"]])
