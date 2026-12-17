"""Text handling shared by every experiment: script detection, emoji removal, normalisation, the MYC-LSTM tokenizer
and a rough language guess for Latin-script text.

Copied from the executed notebooks (run 1: MYC data cells and the RNN baseline cell; run 2: language-guess helper).
"""
import re, unicodedata
import pandas as pd

AR = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")                  # Arabic Unicode blocks
LA = re.compile(r"[A-Za-z]")                                      # Latin letters
EMOJI_RE = re.compile("[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\u2764\uFE0F\u200D]")

def detect_script(t):
    a, l = len(AR.findall(t)), len(LA.findall(t))
    if a == 0 and l == 0: return "none"            # emoji or digits only
    if a >= 0.8 * (a + l): return "arabic"
    if l >= 0.8 * (a + l): return "latin"
    return "mixed"

def normalize(t):
    t = re.sub(r"[^\w\s]", " ", t.lower())          # drop emoji and punctuation
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)            # "waaaaa" -> "waa"
    return " ".join(t.split())

def strip_emoji(t):
    t = EMOJI_RE.sub(" ", t)
    t = "".join(" " if (unicodedata.category(ch) in ("So", "Sk", "Cs", "Cf") and not AR.match(ch)) else ch for ch in t)
    return " ".join(t.split())

has_emoji = lambda t: bool(EMOJI_RE.search(t))

# ---------------- MYC-LSTM preprocessing (re-implementation of the MYC paper: normalisation and Darija stop words) ----------------
STOP = set()
def load_stop_words(myc_dir):
    """MYC's Darija stop-word list (Stop_words.csv in the MYC repository)."""
    global STOP
    STOP = set(pd.read_csv(f"{myc_dir}/Stop_words.csv", encoding="utf-16", header=None)[0].astype(str).str.lower())
    return STOP

AR_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
def myc_tokens(t):
    t = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", t)
    t = AR_DIAC.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t).replace("ة", "ه").replace("ى", "ي").lower()
    t = re.sub(r"(.)\1{2,}", r"\1", t)                                   # waaaaa -> wa
    t = re.sub(r"(?<![^\W\d_])\d+(?![^\W\d_])", " ", t)                  # stand-alone numbers (Arabizi digits inside words stay)
    t = EMOJI_RE.sub(lambda m: f" {m.group(0)} ", t)                     # each emoji becomes its own token
    t = re.sub(r"[^\w\s\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿]", " ", t)
    return [w for w in t.split() if w not in STOP and w not in ("‍", "️")]

# ---------------- rough language guess for Latin-script text (run 2) ----------------
FR = set("le la les de des du un une et est pas pour que qui je tu il elle nous vous ils très tres bien merci bravo mais avec sur dans ce cette ça ca vraiment super belle bonne bon courage félicitations felicitations toujours tout tous mon ma mes ton ta tes votre notre c'est cest suis es sont être".split())
EN = set("the is and you this very good love great nice are for with thank thanks best amazing like can what your my so just".split())
DA = set("ghir bzaf mashi machi kayn kayna dyal dyalk diyal hna wach zwin zwina wallah walakin bghit daba mzyan khouya khoya 3afak safi lah hadchi hada hadi nta nti ana ma3lich mabrouk 3la m3a 7ta 3ndi 3and kolchi bhal 3lik rabi rbi hamdullah hamdulillah machallah kifach chno chnou wakha".split())
def lang_hint(t):
    w = re.findall(r"[a-z0-9']+", t.lower()); f, e, d_ = sum(x in FR for x in w), sum(x in EN for x in w), sum(x in DA for x in w)
    if d_ >= 1 and d_ >= max(f, e): return "darija?"
    if f >= 2 and f > e: return "french?"
    if e >= 2 and e > f: return "english?"
    return "unclear"
