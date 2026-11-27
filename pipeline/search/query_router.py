import os
import re
import time
import difflib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None


# =============================================================================
# 1. CHITCHAT / GREETING DETECTION (EXACT + VOCATIVES + SLANG + SAFE FUZZY)
# =============================================================================

NON_LLM_QUERIES: Dict[str, List[str]] = {
    "greetings": [
        "hi", "hi there", "hello", "hello there", "hey", "hey there",
        "hiya", "howdy", "sup", "yo", "greetings", "hola", "bonjour",
        "good morning", "good afternoon", "good evening", "good day",
        "morning", "evening", "afternoon",
        "namaste", "namaskar", "pranam", "salaam", "salam", "vanakkam", "sat sri akal",
        "whats up", "what is up", "wassup", "how are you", "how r you",
        "how are you doing", "how is it going", "hows it going", "how do you do",
        "nice to meet you", "good to see you", "long time no see",
        "kaise ho", "kya haal hai", "kya hal hai", "sab badhiya",
    ],
    "farewells": [
        "bye", "bye bye", "byebye", "goodbye", "good bye",
        "good night", "goodnight", "night", "gn",
        "see you", "see ya", "see you later", "see you soon", "talk to you later", "ttyl",
        "take care", "cya", "later", "tata", "peace", "peace out", "catch you later",
        "have a nice day", "have a good day", "alvida", "chalta hu", "milte hain",
    ],
    "gratitude": [
        "thanks", "thank you", "thank u", "thanks a lot", "thank you so much",
        "thanks so much", "thanks very much", "thank you very much", "many thanks",
        "thx", "ty", "tysm", "tyvm", "tq", "appreciate it", "much appreciated",
        "cheers", "grateful", "shukriya", "dhanyavaad", "dhanyawad",
    ],
    "acknowledgments": [
        "ok", "okay", "okie", "okey", "kk", "k", "got it", "understood", "noted",
        "cool", "great", "nice", "awesome", "perfect", "sweet", "super", "wonderful",
        "sure", "alright", "all right", "fine", "yes", "yeah", "yep", "yup",
        "no", "nope", "nah", "nvm", "never mind", "nevermind", "sorry", "my bad",
        "haan", "hanji", "nahi", "acha", "accha", "thik hai", "theek hai", "sahi hai",
    ],
    "bot_identity": [
        "who are you", "what are you", "what is your name", "whats your name",
        "what can you do", "what do you do", "what can u do", "how do you work",
        "how does this work", "how to use", "how to search",
        "help", "help me", "menu", "commands", "options", "guide",
        "are you a bot", "are you ai", "are you human", "are you real",
        "introduce yourself", "about you",
    ],
    "ping_test": [
        "test", "testing", "ping", "check", "checking", "hello world", "hi world",
        "are you there", "you there", "u there", "wake up", "working",
    ],
}

DEFAULT_RESPONSES: Dict[str, str] = {
    "greetings": "Hello! Describe any image, person, character, color, or screen format to search your library.",
    "farewells": "Goodbye! Come back anytime you want to search your images.",
    "gratitude": "You're welcome! Type a description or filter (like 'wide screen' or 'red photo') anytime.",
    "acknowledgments": "Got it! Enter a description or upload an image whenever you're ready to search.",
    "bot_identity": (
        "I'm ALICE, your multimodal image search assistant. You can search by text, upload a photo, "
        "combine both, or filter by attributes like 'tall red photo' or 'wide screen wallpaper'."
    ),
    "ping_test": "ALICE is online and ready! Enter a visual description or upload an image to search.",
    "empty": "Please type a word, visual description, or upload an image so I can search for you.",
    "non_visual_qa": (
        "I'm an image search engine, not a general chat or math assistant.\n"
        "Try describing an image (e.g., 'red sports car', 'sunset wallpaper') or uploading a photo!"
    ),

}

# Conversational vocatives/fillers allowed alongside a greeting/farewell/thanks
# (e.g., "hi there", "hello alice", "thanks bro", "bye guys")
# Note: Never matches alone (so "alice" alone still searches for Alice images).
CHITCHAT_STARTERS: Dict[str, str] = {
    "hi": "greetings",
    "hello": "greetings",
    "hey": "greetings",
    "hiya": "greetings",
    "howdy": "greetings",
    "yo": "greetings",
    "namaste": "greetings",
    "namaskar": "greetings",
    "hola": "greetings",
    "good morning": "greetings",
    "good afternoon": "greetings",
    "good evening": "greetings",
    "bye": "farewells",
    "goodbye": "farewells",
    "good night": "farewells",
    "see you": "farewells",
    "thanks": "gratitude",
    "thank you": "gratitude",
    "thx": "gratitude",
    "ty": "gratitude",
    "ok": "acknowledgments",
    "okay": "acknowledgments",
    "sorry": "acknowledgments",
}

CHITCHAT_VOCATIVES: Set[str] = {
    "there", "alice", "bot", "ai", "assistant",
    "bro", "bruh", "buddy", "bud", "mate", "pal", "friend", "friends",
    "guys", "everyone", "everybody", "all", "folks", "team",
    "sir", "madam", "maam", "boss", "chief", "dude", "man", "yaar", "bhai", "ji",
    "again", "now", "today", "please", "pls", "plz",
}

# Common chat abbreviations / phonetic typos normalized before lookup
SLANG_TOKEN_MAP: Dict[str, str] = {
    "helo": "hello", "hlo": "hello", "hlw": "hello", "hellow": "hello", "hllo": "hello",
    "hii": "hi", "hy": "hi", "hye": "hey", "heya": "hey", "thx": "thanks",
    "gud": "good", "gd": "good", "gdd": "good",
    "mrng": "morning", "mng": "morning", "mrning": "morning", "mornin": "morning", "morn": "morning",
    "evng": "evening", "evning": "evening", "eve": "evening",
    "aftrnoon": "afternoon", "afternun": "afternoon",
    "nit": "night", "nyt": "night", "nght": "night", "nite": "night", "n8": "night",
    "gm": "good morning", "gn": "good night", "ge": "good evening", "ga": "good afternoon",
    "thnx": "thanks", "thnks": "thanks", "thanx": "thanks", "tnx": "thanks", "thk": "thanks",
    "thnk": "thank", "tysm": "thank you", "tyvm": "thank you", "tq": "thanks",
    "u": "you", "ur": "your", "r": "are", "wat": "what", "wht": "what", "hlp": "help",
    "plz": "please", "pls": "please", "byee": "bye", "by": "bye", "gudbye": "goodbye",
    "okie": "okay", "okey": "okay", "okk": "ok", "alr": "alright", "namastey": "namaste",
    "wassup": "whats up", "wazzup": "whats up", "sry": "sorry", "thnku": "thank you",
    "kese": "kaise", "kya": "kya", "hal": "haal",
}

INTENT_LOOKUP: Dict[str, str] = {
    phrase: category
    for category, phrases in NON_LLM_QUERIES.items()
    for phrase in phrases
}

# Only phrases >= 5 chars or multi-word are eligible for fuzzy edit-distance matching
# (prevents visual words like "hit", "eye", "mice", "pool", "rice", "car" from false-matching)
_FUZZY_BLOCKLIST = {"nice", "cool", "great", "fine", "sure", "later", "morning", "evening", "night", "test", "check"}
FUZZY_CANDIDATES: Dict[str, str] = {
    phrase: cat
    for phrase, cat in INTENT_LOOKUP.items()
    if (len(phrase) >= 5 or " " in phrase) and phrase not in _FUZZY_BLOCKLIST
}

# Media words that explicitly indicate an image-search request (bypass chitchat)
MEDIA_KEYWORDS: Set[str] = {
    "photo", "photos", "pic", "pics", "picture", "pictures", "image", "images", "img", "imgs",
    "wallpaper", "wallpapers", "background", "backgrounds", "bg",
    "gif", "gifs", "meme", "memes", "card", "cards", "status",
    "quote", "quotes", "poster", "posters", "template", "templates",
    "banner", "banners", "avatar", "dp", "icon", "icons", "screenshot", "screenshots",
    "containing", "with", "screen", "widescreen", "portrait", "landscape",
}

# Generic filler/noise words stripped when cleaning a query
SEARCH_NOISE_WORDS: Set[str] = {
    "photo", "photos", "pic", "pics", "picture", "pictures", "image", "images", "img", "imgs",
    "containing", "show", "me", "find", "search", "give", "get", "want", "need", "some", "any",
    "please", "for", "of", "in", "a", "an", "the", "with", "color", "colour", "colored", "coloured",
    "type", "style", "format", "size", "resolution", "res", "quality", "looking",
}


# =============================================================================
# 2. METADATA / ATTRIBUTE PARSING TABLES (COLORS, ORIENTATION, ASPECT, DEVICES)
# =============================================================================

COLOR_SYNONYMS: Dict[str, List[str]] = {
    "red": ["red", "crimson", "scarlet", "maroon"],
    "crimson": ["red", "crimson"],
    "maroon": ["red", "maroon"],
    "blue": ["blue", "navy", "azure", "cobalt"],
    "navy": ["navy", "blue"],
    "cyan": ["cyan", "teal", "aqua", "turquoise"],
    "teal": ["teal", "cyan"],
    "aqua": ["aqua", "cyan"],
    "green": ["green", "emerald", "olive", "lime"],
    "emerald": ["green", "emerald"],
    "olive": ["olive", "green"],
    "yellow": ["yellow", "gold", "golden", "amber"],
    "gold": ["gold", "yellow"],
    "golden": ["gold", "yellow"],
    "orange": ["orange", "amber", "peach"],
    "purple": ["purple", "violet", "lavender", "magenta"],
    "violet": ["violet", "purple"],
    "magenta": ["magenta", "pink", "purple"],
    "pink": ["pink", "rose", "magenta"],
    "brown": ["brown", "tan", "beige", "chestnut"],
    "beige": ["beige", "tan", "cream"],
    "tan": ["tan", "beige", "brown"],
    "black": ["black", "dark"],
    "dark": ["black", "dark"],
    "white": ["white", "light", "ivory"],
    "gray": ["gray", "grey", "silver"],
    "grey": ["gray", "grey", "silver"],
    "silver": ["silver", "gray", "grey"],
}

GEOMETRY_PHRASE_RULES: List[Tuple[str, Dict[str, Any]]] = [
    ("wide screen", {"orientation": "landscape", "min_aspect_ratio": 1.45, "target_aspect_ratio": 16 / 9}),
    ("ultra wide", {"orientation": "landscape", "min_aspect_ratio": 2.0, "target_aspect_ratio": 21 / 9, "device": "ultrawide"}),
    ("dual monitor", {"orientation": "landscape", "min_aspect_ratio": 2.0, "target_aspect_ratio": 21 / 9, "device": "ultrawide"}),
    ("lock screen", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile", "prefer_wallpaper": True}),
    ("home screen", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile", "prefer_wallpaper": True}),
    ("full hd", {"min_long_edge": 1600}),
    ("high res", {"min_long_edge": 1600}),
    ("high resolution", {"min_long_edge": 1600}),
    ("black and white", {"colors": ["black", "white", "gray", "grey"]}),
    ("black white", {"colors": ["black", "white", "gray", "grey"]}),
    ("widescreen", {"orientation": "landscape", "min_aspect_ratio": 1.45, "target_aspect_ratio": 16 / 9}),
    ("ultrawide", {"orientation": "landscape", "min_aspect_ratio": 2.0, "target_aspect_ratio": 21 / 9, "device": "ultrawide"}),
    ("panoramic", {"orientation": "landscape", "min_aspect_ratio": 1.9, "target_aspect_ratio": 2.2}),
    ("panorama", {"orientation": "landscape", "min_aspect_ratio": 1.9, "target_aspect_ratio": 2.2}),
    ("landscape", {"orientation": "landscape", "min_aspect_ratio": 1.18}),
    ("horizontal", {"orientation": "landscape", "min_aspect_ratio": 1.18}),
    ("wide", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 9}),
    ("portrait", {"orientation": "portrait", "max_aspect_ratio": 0.85}),
    ("vertical", {"orientation": "portrait", "max_aspect_ratio": 0.85}),
    ("tall", {"orientation": "portrait", "max_aspect_ratio": 0.85}),
    ("square", {"orientation": "square", "min_aspect_ratio": 0.85, "max_aspect_ratio": 1.18, "target_aspect_ratio": 1.0}),
    ("phone", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile"}),
    ("mobile", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile"}),
    ("smartphone", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile"}),
    ("iphone", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile"}),
    ("android", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile"}),
    ("lockscreen", {"orientation": "portrait", "max_aspect_ratio": 0.85, "target_aspect_ratio": 9 / 16, "device": "mobile", "prefer_wallpaper": True}),
    ("desktop", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 9, "device": "desktop"}),
    ("laptop", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 10, "device": "desktop"}),
    ("pc", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 9, "device": "desktop"}),
    ("computer", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 9, "device": "desktop"}),
    ("monitor", {"orientation": "landscape", "min_aspect_ratio": 1.45, "target_aspect_ratio": 16 / 9, "device": "desktop"}),
    ("macbook", {"orientation": "landscape", "min_aspect_ratio": 1.40, "target_aspect_ratio": 16 / 10, "device": "desktop"}),
    ("tv", {"orientation": "landscape", "min_aspect_ratio": 1.60, "target_aspect_ratio": 16 / 9, "device": "tv"}),
    ("tablet", {"min_aspect_ratio": 0.65, "max_aspect_ratio": 1.55, "device": "tablet"}),
    ("ipad", {"min_aspect_ratio": 0.65, "max_aspect_ratio": 1.55, "device": "tablet"}),
    ("4k", {"min_long_edge": 3000}),
    ("uhd", {"min_long_edge": 3000}),
    ("2k", {"min_long_edge": 2000}),
    ("1440p", {"min_long_edge": 2000}),
    ("1080p", {"min_long_edge": 1600}),
    ("fhd", {"min_long_edge": 1600}),
    ("hd", {"min_long_edge": 1200}),
    ("monochrome", {"colors": ["black", "white", "gray", "grey"]}),
    ("bw", {"colors": ["black", "white", "gray", "grey"]}),
]

_MATH_EXPR_RE = re.compile(
    r"^(?:what\s+is\s+|calculate\s+|solve\s+|evaluate\s+)?[\d\s\+\-\*\/\%\^\(\)\.\=xX]+\??$"
)
_NON_VISUAL_PREFIXES = (
    "what is ", "whats ", "what are ", "who is ", "whos ", "who are ",
    "why is ", "why are ", "why do ", "when is ", "when was ", "where is ",
    "how do i ", "how can i ", "how to ", "tell me ", "explain ", "define ",
    "write ", "code ", "calculate ", "solve ", "translate ",
)

WALLPAPER_WORDS: Set[str] = {"wallpaper", "wallpapers", "background", "backgrounds", "bg"}
_ASPECT_RATIO_RE = re.compile(r"\b(\d{1,2})\s*[:x/]\s*(\d{1,2})\b", re.IGNORECASE)


@dataclass
class QueryRouteResult:
    route_type: str  # "chitchat" | "metadata_only" | "semantic" | "semantic_with_filters"
    raw_query: str
    cleaned_query: str = ""
    bot_response: Optional[str] = None
    chitchat_category: Optional[str] = None
    filters: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_hard_geometry_filters(self) -> bool:
        return any(
            k in self.filters
            for k in ("orientation", "min_aspect_ratio", "max_aspect_ratio", "target_aspect_ratio", "min_long_edge")
        )


# =============================================================================
# 3. TEXT NORMALIZATION & FUZZY CHITCHAT ENGINE
# =============================================================================

def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s:/-]", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _collapse_repeats(word: str, max_repeat: int = 1) -> str:
    if max_repeat == 1:
        return re.sub(r"(.)\1+", r"\1", word)
    return re.sub(r"(.)\1{2,}", r"\1\1", word)


def _expand_slang_phrase(cleaned_text: str) -> str:
    tokens: List[str] = []
    for raw_tok in cleaned_text.split():
        tok = SLANG_TOKEN_MAP.get(raw_tok)
        if tok is None:
            c2 = _collapse_repeats(raw_tok, max_repeat=2)
            c1 = _collapse_repeats(raw_tok, max_repeat=1)
            tok = SLANG_TOKEN_MAP.get(c2) or SLANG_TOKEN_MAP.get(c1) or c2
        tokens.extend(tok.split())
    return " ".join(tokens)


def _match_starter_plus_vocatives(phrase: str) -> Optional[str]:
    """
    Matches any chitchat starter ('hi', 'hello', 'hey', 'thanks', 'bye', etc.)
    followed exclusively by conversational vocatives ('there', 'alice', 'bro', 'guys', etc.).
    """
    words = phrase.split()
    if len(words) < 2:
        return None

    # Check 2-word starters first (e.g., "good morning alice", "thank you bro")
    if len(words) >= 3:
        two_word = f"{words[0]} {words[1]}"
        if two_word in CHITCHAT_STARTERS and all(w in CHITCHAT_VOCATIVES for w in words[2:]):
            return CHITCHAT_STARTERS[two_word]

    # Check 1-word starters (e.g., "hi there", "hello alice", "thanks buddy")
    if words[0] in CHITCHAT_STARTERS and all(w in CHITCHAT_VOCATIVES for w in words[1:]):
        return CHITCHAT_STARTERS[words[0]]

    return None


def detect_chitchat(user_input: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Detects greetings, farewells, gratitude, acknowledgments, bot identity questions,
    and symbol-only inputs using exact lookup, vocative composition, repeat-collapsing,
    slang expansion, and false-positive-safe fuzzy matching.
    """
    if not user_input or not re.search(r"[a-zA-Z0-9]", user_input):
        return True, "empty", DEFAULT_RESPONSES["empty"]

    cleaned = re.sub(r"[^\w\s]", " ", user_input.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    raw_words = cleaned.split()

    # Never treat media-search queries as chitchat (e.g. "good morning photos", "thank you card")
    if set(raw_words).intersection(MEDIA_KEYWORDS):
        return False, None, None

    # 0. Intercept math expressions & non-visual general-knowledge prompts
    if _MATH_EXPR_RE.match(user_input.strip()) and any(op in user_input for op in "+-*/=%^"):
        return True, "non_visual_qa", DEFAULT_RESPONSES["non_visual_qa"]

    if any(cleaned.startswith(p) for p in _NON_VISUAL_PREFIXES):
        return True, "non_visual_qa", DEFAULT_RESPONSES["non_visual_qa"]

    # Only evaluate short messages (<= 5 words) as standalone chitchat
    if len(raw_words) > 5:
        return False, None, None

    collapsed_1 = " ".join(_collapse_repeats(w, 1) for w in raw_words)
    collapsed_2 = " ".join(_collapse_repeats(w, 2) for w in raw_words)
    expanded = _expand_slang_phrase(cleaned)

    # 1. Exact & vocative-composed checks across normalized variants
    for variant in (cleaned, collapsed_2, collapsed_1, expanded):
        cat = INTENT_LOOKUP.get(variant) or _match_starter_plus_vocatives(variant)
        if cat:
            return True, cat, DEFAULT_RESPONSES[cat]

    # 2. Safe fuzzy check on expanded phrase (guards against short-word collisions)
    candidate_text = expanded
    if len(candidate_text) >= 4:
        best_ratio = 0.0
        best_cat: Optional[str] = None
        for phrase, cat in FUZZY_CANDIDATES.items():
            if abs(len(candidate_text.split()) - len(phrase.split())) > 1:
                continue
            if abs(len(candidate_text) - len(phrase)) > max(2, len(phrase) // 4):
                continue

            ratio = difflib.SequenceMatcher(None, candidate_text, phrase).ratio()
            min_ratio = 0.84 if " " not in phrase else 0.78
            if ratio >= min_ratio and ratio > best_ratio:
                best_ratio = ratio
                best_cat = cat

        if best_cat:
            return True, best_cat, DEFAULT_RESPONSES[best_cat]

    return False, None, None


# =============================================================================
# 4. METADATA FILTER EXTRACTION (COLORS, ORIENTATION, ASPECT, DEVICE)
# =============================================================================

def extract_query_filters(user_input: str) -> Tuple[str, Dict[str, Any]]:
    working = normalize_text(user_input)
    filters: Dict[str, Any] = {}
    extracted_colors: List[str] = []

    def _consume_ratio(match: re.Match) -> str:
        num = int(match.group(1))
        den = int(match.group(2))
        if 1 <= num <= 32 and 1 <= den <= 32:
            ratio = num / float(den)
            filters["target_aspect_ratio"] = round(ratio, 4)
            filters["min_aspect_ratio"] = round(max(0.1, ratio - 0.16), 4)
            filters["max_aspect_ratio"] = round(ratio + 0.16, 4)
            if ratio < 0.85:
                filters["orientation"] = "portrait"
            elif ratio > 1.18:
                filters["orientation"] = "landscape"
            else:
                filters["orientation"] = "square"
            return " "
        return match.group(0)

    working = _ASPECT_RATIO_RE.sub(_consume_ratio, working)

    words_before = working.split()
    if set(words_before).intersection(WALLPAPER_WORDS):
        filters["prefer_wallpaper"] = True
        working = " ".join(w for w in words_before if w not in WALLPAPER_WORDS)

    for phrase, rule in GEOMETRY_PHRASE_RULES:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        if pattern.search(working):
            working = pattern.sub(" ", working)
            for k, v in rule.items():
                if k == "colors":
                    extracted_colors.extend(v)
                elif k == "min_long_edge":
                    filters[k] = max(filters.get(k, 0), int(v))
                elif k not in filters:
                    filters[k] = v

    working_clean = re.sub(r"[^\w\s]", " ", working)
    raw_tokens = [t for t in working_clean.split() if t]

    color_tokens_found: List[str] = []
    subject_tokens: List[str] = []
    for tok in raw_tokens:
        if tok in COLOR_SYNONYMS:
            color_tokens_found.append(tok)
            extracted_colors.extend(COLOR_SYNONYMS[tok])
        elif tok not in SEARCH_NOISE_WORDS:
            subject_tokens.append(tok)

    if extracted_colors:
        filters["colors"] = list(dict.fromkeys(extracted_colors))

    if subject_tokens:
        kept = [
            t for t in raw_tokens
            if (t in subject_tokens) or (t in color_tokens_found)
        ]
        cleaned_semantic = " ".join(kept)
    else:
        cleaned_semantic = ""

    return cleaned_semantic, filters


def route_query(user_input: Optional[str], has_image: bool = False) -> QueryRouteResult:
    raw = (user_input or "").strip()
    if not raw:
        if has_image:
            return QueryRouteResult(route_type="semantic", raw_query="", cleaned_query="")
        return QueryRouteResult(
            route_type="chitchat",
            raw_query="",
            bot_response=DEFAULT_RESPONSES["empty"],
            chitchat_category="empty",
        )

    is_chat, chat_cat, chat_resp = detect_chitchat(raw)
    if is_chat:
        if has_image:
            return QueryRouteResult(route_type="semantic", raw_query=raw, cleaned_query="")
        return QueryRouteResult(
            route_type="chitchat",
            raw_query=raw,
            bot_response=chat_resp,
            chitchat_category=chat_cat,
        )

    cleaned_semantic, filters = extract_query_filters(raw)

    has_meta_filter = bool(
        filters.get("colors")
        or filters.get("orientation")
        or filters.get("min_aspect_ratio")
        or filters.get("max_aspect_ratio")
        or filters.get("target_aspect_ratio")
        or filters.get("min_long_edge")
        or filters.get("prefer_wallpaper")
    )

    if not cleaned_semantic and has_meta_filter:
        return QueryRouteResult(
            route_type="metadata_only" if not has_image else "semantic_with_filters",
            raw_query=raw,
            cleaned_query="",
            filters=filters,
        )

    final_semantic = cleaned_semantic if cleaned_semantic else raw
    has_geom = any(
        k in filters
        for k in ("orientation", "min_aspect_ratio", "max_aspect_ratio", "target_aspect_ratio", "min_long_edge")
    )

    return QueryRouteResult(
        route_type="semantic_with_filters" if has_geom else "semantic",
        raw_query=raw,
        cleaned_query=final_semantic,
        filters=filters if has_geom else {},
    )


# =============================================================================
# 5. FAST METADATA-ONLY SEARCH & HARD GEOMETRY FILTERING ON VECTORINDEX
# =============================================================================

def _resolve_image_dims(img_info: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    w = img_info.get("width")
    h = img_info.get("height")
    if w and h:
        return int(w), int(h)

    path = img_info.get("image_path")
    if path and PILImage is not None and os.path.isfile(path):
        try:
            with PILImage.open(path) as im:
                img_info["width"] = int(im.width)
                img_info["height"] = int(im.height)
                return img_info["width"], img_info["height"]
        except Exception:
            pass
    return None, None


def _matches_geometry_filters(w: Optional[int], h: Optional[int], filters: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
    needs_dims = any(
        k in filters
        for k in ("orientation", "min_aspect_ratio", "max_aspect_ratio", "target_aspect_ratio", "min_long_edge")
    )
    if not needs_dims:
        return True, 1.0, []

    if not w or not h or h <= 0:
        return False, 0.0, []

    ratio = w / float(h)
    long_edge = max(w, h)
    reasons: List[str] = []

    orient = filters.get("orientation")
    if orient == "portrait" and ratio >= 0.90:
        return False, 0.0, []
    if orient == "landscape" and ratio <= 1.12:
        return False, 0.0, []
    if orient == "square" and not (0.82 <= ratio <= 1.22):
        return False, 0.0, []

    min_ar = filters.get("min_aspect_ratio")
    max_ar = filters.get("max_aspect_ratio")
    if min_ar is not None and ratio < float(min_ar):
        return False, 0.0, []
    if max_ar is not None and ratio > float(max_ar):
        return False, 0.0, []

    min_le = filters.get("min_long_edge")
    if min_le is not None and long_edge < int(min_le):
        return False, 0.0, []

    target_ar = filters.get("target_aspect_ratio")
    if target_ar:
        diff = abs(ratio - float(target_ar)) / max(float(target_ar), 0.25)
        geom_score = max(0.55, 1.0 - min(0.45, diff))
    else:
        geom_score = 0.90

    if orient:
        reasons.append(f"orientation({orient}, {w}x{h}, ar={ratio:.2f})")
    elif target_ar:
        reasons.append(f"aspect_ratio({w}x{h}, ar={ratio:.2f})")
    if min_le:
        reasons.append(f"resolution({w}x{h})")

    return True, geom_score, reasons


def run_metadata_only_search(vector_index: Any,
                             filters: Dict[str, Any],
                             top_k: int = 12,
                             text_query: Optional[str] = None,
                             weights_version: str = "metadata_fast_path") -> Dict[str, Any]:
    t0 = time.perf_counter()
    vector_index.ensure_fresh()

    colors = filters.get("colors") or []
    color_scores = vector_index.compute_color_scores(colors) if colors else {}
    prefer_wallpaper = bool(filters.get("prefer_wallpaper"))

    scored: List[Dict[str, Any]] = []
    for img_id, img_info in vector_index.images.items():
        if not img_info.get("valid_size", True):
            continue

        c_score = 0.0
        reasons: List[str] = []

        if colors:
            c_score = float(color_scores.get(img_id, 0.0))
            if c_score <= 0.0:
                continue
            reasons.append(f"color_match(sim={c_score:.2f})")

        w, h = _resolve_image_dims(img_info)
        geom_ok, geom_score, geom_reasons = _matches_geometry_filters(w, h, filters)
        if not geom_ok:
            continue
        reasons.extend(geom_reasons)

        long_edge = max(w or 0, h or 0)
        res_bonus = min(0.10, (long_edge / 2560.0) * 0.10) if (prefer_wallpaper or long_edge >= 1000) else 0.0
        if prefer_wallpaper and long_edge > 0:
            reasons.append(f"wallpaper({w}x{h})")

        if colors and geom_reasons:
            final_score = min(1.0, (0.60 * c_score) + (0.35 * geom_score) + res_bonus)
        elif colors:
            final_score = min(1.0, (0.90 * c_score) + res_bonus)
        else:
            final_score = min(1.0, (0.90 * geom_score) + res_bonus)

        scored.append({
            "image_id": img_id,
            "image_path": img_info["image_path"],
            "metadata": img_info["metadata"],
            "final_score": round(final_score, 4),
            "visual_score": 0.0,
            "text_score": round(final_score, 4),
            "match_reasons": reasons or ["metadata_filter"],
            "matched_detections": [],
            "text_details": {"color_sim": round(c_score, 4), "applied_filters": filters},
            "_sort_key": (final_score, long_edge, img_id),
        })

    scored.sort(key=lambda x: x["_sort_key"], reverse=True)
    matches = scored[:top_k]
    for m in matches:
        m.pop("_sort_key", None)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "search_mode": "metadata_filter",
        "query_image": None,
        "text_query": text_query,
        "query_analysis": {
            "embedding_dim": None,
            "image_metadata": None,
            "detected_objects": [],
            "text_expansion": None,
            "applied_filters": filters,
            "weights_version": weights_version,
            "retrieval_ms": elapsed_ms,
        },
        "total_matches": len(matches),
        "matches": matches,
    }


def apply_hard_filters_to_matches(matches: List[Dict[str, Any]],
                                  vector_index: Any,
                                  hard_filters: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not hard_filters or not matches:
        return matches

    geom_only = {
        k: v for k, v in hard_filters.items()
        if k in ("orientation", "min_aspect_ratio", "max_aspect_ratio", "target_aspect_ratio", "min_long_edge")
    }
    if not geom_only:
        return matches

    filtered: List[Dict[str, Any]] = []
    for m in matches:
        img_info = vector_index.images.get(m["image_id"])
        if not img_info:
            continue
        w, h = _resolve_image_dims(img_info)
        ok, _, reasons = _matches_geometry_filters(w, h, geom_only)
        if ok:
            if reasons:
                m.setdefault("match_reasons", []).extend(reasons)
            filtered.append(m)
    return filtered


if __name__ == "__main__":
    test_queries = [
        "Hi there",
        "helo there!",
        "hello alice",
        "hey bro",
        "gud mrng",
        "kaise ho",
        "thanks buddy",
        "bye guys",
        "ping",
        "hello kitty",
        "hey arnold",
        "alice",
        "good morning containing message photos",
        "red color photo",
        "wide screen",
        "tall red sports car",
    ]
    for q in test_queries:
        res = route_query(q, has_image=False)
        print(f"Input: '{q}' -> route={res.route_type} | cleaned='{res.cleaned_query}' | filters={res.filters}")