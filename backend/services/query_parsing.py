"""Read topics, price limits and small talk from a chat message."""
import re
from typing import Dict, List, Optional, Set

# Words that name a topic, and the catalog categories where that topic can live.
# The catalog mixes the synthetic, DummyJSON and FakeStore category names.
TOPICS = {
    "Electronics": (
        "electronics electronic tech technology gadget device",
        "electronics, laptops, smartphones, tablets, mobile-accessories",
    ),
    "Audio": (
        "earphone headphone headset earbud speaker audio sound music",
        "electronics, mobile-accessories",
    ),
    "Computer": (
        "laptop computer pc notebook desktop macbook monitor keyboard",
        "electronics, laptops, tablets",
    ),
    "Phone": (
        "phone smartphone mobile iphone android",
        "electronics, smartphones, mobile-accessories",
    ),
    "Camera": ("camera photography dslr mirrorless lens", "electronics, mobile-accessories"),
    "Home": (
        "home house furniture decoration interior",
        "home, furniture, home-decoration, kitchen-accessories",
    ),
    "Lighting": ("light bulb lamp lighting led", "home, furniture, home-decoration"),
    "Kitchen": (
        "kitchen cooking appliance utensil cutlery cookware",
        "home, kitchen-accessories, groceries",
    ),
    "Beauty": (
        "beauty makeup cosmetic cosmetics skincare shampoo",
        "beauty, skin-care, fragrances",
    ),
    "Fragrance": ("perfume fragrance cologne scent", "beauty, fragrances"),
    "Fashion": (
        "fashion clothing clothes apparel outfit shirt pants dress jacket coat sweater",
        "fashion, tops, mens-shirts, womens-dresses, men's clothing, women's clothing",
    ),
    "Shoes": (
        "shoe footwear sneaker boot sandal",
        "fashion, sports, mens-shoes, womens-shoes",
    ),
    "Sports": (
        "sport sports fitness gym exercise workout running jogging marathon athletic",
        "sports, sports-accessories, fashion, mens-shoes, womens-shoes",
    ),
    "Books": ("book novel literature cookbook textbook ebook", "books"),
}

FILLER = set(
    "a an the and or for to of in on with my your me i i'm im we you it is are was be can could "
    "would please find search show get need want looking look seeking help some any good best "
    "top recommend suggest something under below over above less more than up between around "
    "about budget cheap price priced dollars dollar bucks max maximum min minimum least most".split()
)
SMALL_TALK = {
    "greeting": r"\b(?:hi|hello|hey|howdy|good (?:morning|afternoon|evening)|how are you|what's up)\b",
    "thanks": r"\b(?:thank you|thanks|appreciate|grateful)\b",
}
POLITE = set(
    "a again all and awesome cool everyone for great help i it lot much nice ok okay perfect so "
    "that that's the there this today very was is you your".split()
)

NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(k\b)?"
MONEY = rf"(?:\$\s*{NUMBER}|{NUMBER}\s*(?:dollars?|bucks|usd)\b)"
# A bare number counts as money after "under" or "budget", unless a unit follows it.
UNIT = (
    r"(?!\d|,\d|\.\d|\s*(?:-?inch(?:es)?|in\b|[\"%]|(?:gb|tb|mb|mm|cm|kg|lbs?|oz|ml|hz|mah|mp|watts?|w|"
    r"hours?|hrs?|minutes?|days?|weeks?|months?|years?|stars?|pages?|pieces?|packs?|people)\b))"
)
AMOUNT = rf"(?:\$\s*{NUMBER}|{NUMBER}{UNIT})"
AT_MOST = (
    r"(?:under|below|less than|cheaper than|no more than|not more than|at most|up to|"
    r"max(?:imum)?(?: of)?|budget(?: is| of|:)?)"
)
AT_LEAST = r"(?:over|above|more than|at least|min(?:imum)?(?: of)?|starting at|from)"


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower())


def _money(match: Optional[re.Match], first: int = 1) -> Optional[float]:
    """Read the next amount in a match. Each amount fills one of two group pairs."""
    if not match:
        return None
    for group in (first, first + 2):
        if match[group]:
            return float(match[group].replace(",", "")) * (1000 if match[group + 1] else 1)
    return None


def price_limits(message: str) -> Dict[str, float]:
    """Return price_min and price_max for the limits a shopper states."""
    text = message.lower()
    both = re.search(rf"(?:between\s+)?{MONEY}\s*(?:-|to|and)\s*{AMOUNT}", text) or re.search(
        rf"between\s+{AMOUNT}\s+and\s+{AMOUNT}", text
    )
    if both:
        low, high = sorted((_money(both), _money(both, 5)))
        return {"price_min": low, "price_max": high}

    limits: Dict[str, float] = {}
    high = _money(
        re.search(rf"\b{AT_MOST}\s*{AMOUNT}", text)
        or re.search(rf"{MONEY}\s*(?:or (?:less|under|below)|max(?:imum)?|budget)\b", text)
    )
    low = _money(
        re.search(rf"\b(?<!no )(?<!not ){AT_LEAST}\s*{MONEY}", text)
        or re.search(rf"{MONEY}\s*(?:or (?:more|over|above)|and up|minimum)\b", text)
    )
    if high is not None:
        limits["price_max"] = high
    if low is not None:
        limits["price_min"] = low
    if limits:
        return limits
    target = _money(re.search(MONEY, text))
    if target is not None:
        # "a $500 laptop" and "around $500" both mean near that price.
        return {"price_min": round(target * 0.8, 2), "price_max": round(target * 1.2, 2)}
    return {}


def find_topics(message: str) -> List[str]:
    """Return the topics named in a message, in the order they appear."""
    found: List[str] = []
    for word in _words(message):
        for topic, (names, _) in TOPICS.items():
            if topic not in found and any(word in (name, name + "s", name + "es") for name in names.split()):
                found.append(topic)
    return found


def topic_categories(topics: List[str]) -> Set[str]:
    """Return lower-case catalog categories where the topics can live."""
    return {name.strip() for topic in topics for name in TOPICS[topic][1].split(",")}


def search_words(message: str) -> List[str]:
    """Return the words worth matching, without prices or filler."""
    text = re.sub(MONEY, " ", message.lower())
    return [word for word in _words(text) if word not in FILLER and not word.isdigit()]


def small_talk(message: str) -> Optional[str]:
    """Name the small talk only when the message asks for nothing else."""
    text = message.lower().replace("\u2019", "'")
    for intent, pattern in SMALL_TALK.items():
        if re.search(pattern, text):
            rest = text
            for other in SMALL_TALK.values():
                rest = re.sub(other, " ", rest)
            if not set(_words(rest)) - POLITE:
                return intent
    return None


def in_price_range(price: Optional[float], limits: Dict) -> bool:
    low, high = limits.get("price_min"), limits.get("price_max")
    if low is None and high is None:
        return True
    return price is not None and (low is None or price >= low) and (high is None or price <= high)
