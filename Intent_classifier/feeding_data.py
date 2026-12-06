"""
Feeding data for the 3-class intent classifier.

x : list of user sentences (inputs)
y : list of labels, one per sentence

Two datasets are provided:
  1. generate_data()      -> 1,500 training sentences (500 per label), built by
                             filling many varied templates with random slot words
                             and adding light noise (greetings, typos, "pls").
  2. get_unseen_data()    -> hand-written sentences that are never put in the
                             training data (a small, more honest final check).

Running this file directly also saves the training data to training_data.csv.
"""

import csv
import random
import re

LABELS = ["policy questions", "recommendation system", "agent"]
SAMPLES_PER_LABEL = 500


# ---------------------------------------------------------------------------
# Section 1: Slot words
# A template like "can I {pact} my {item} {cond}" picks one random word from
# each list. Slot values may contain other slots, which are filled too.
# ---------------------------------------------------------------------------
SLOTS = {
    # shared
    "item": [
        "laptop", "phone", "tablet", "camera", "backpack", "smartwatch",
        "keyboard", "monitor", "jacket", "coffee maker", "blender",
        "desk chair", "speaker", "gaming mouse", "printer", "router",
        "gaming console", "e-reader", "air fryer", "mattress", "bike",
        "guitar", "drone", "rice cooker", "suitcase", "headset",
    ],
    "person": [
        "my friend", "my brother", "my sister", "my mom", "my dad",
        "my partner", "my roommate", "my boss", "my manager", "my team",
        "my colleague", "my teacher", "my grandma", "my cousin",
    ],
    "city": [
        "bangkok", "tokyo", "paris", "chiang mai", "london", "seoul",
        "new york", "singapore", "osaka", "phuket",
    ],
    "plan": ["basic", "premium", "family", "student", "pro"],
    "payment": [
        "credit card", "debit card", "paypal account", "bank account",
        "gift card", "store credit",
    ],
    "amount": ["20", "30", "50", "75", "100", "200"],

    # policy questions
    "ptopic": [
        "refund", "return", "exchange", "shipping", "delivery",
        "cancellation", "warranty", "privacy", "payment", "subscription",
        "membership", "price match", "late fee", "data retention", "cookie",
        "account deletion", "gift card", "loyalty points",
        "international shipping", "pre-order",
    ],
    "pact": ["return", "exchange", "cancel", "get a refund for"],
    "cond": [
        "after 30 days", "after two weeks", "if I opened the box",
        "without a receipt", "if it arrives damaged", "if it was on sale",
        "if I changed my mind", "if I already used it",
        "after it has shipped", "if it was a gift", "if the tags are removed",
        "if the size is wrong", "", "",
    ],
    "damage": [
        "water damage", "a cracked screen", "battery problems",
        "accidental drops", "manufacturing defects", "scratches",
        "a broken hinge", "overheating",
    ],
    "country": [
        "thailand", "japan", "the uk", "canada", "australia", "germany",
        "singapore", "the us", "vietnam", "france", "myanmar",
    ],
    "event": [
        "delete my account", "close my account", "cancel my membership",
        "stop using the app", "unsubscribe", "change my plan",
    ],
    "third": ["advertisers", "other companies", "your partners", "third parties"],
    "data": [
        "personal information", "payment details", "purchase history",
        "home address", "phone number", "location data", "browsing history",
    ],
    "payment_event": ["payment", "monthly payment", "subscription payment", "installment"],

    # recommendation system
    "qual": [
        "under 500 dollars", "for gaming", "for a student", "for travel",
        "for working from home", "for photography", "for my daughter",
        "that lasts a long time", "on a budget", "for beginners",
        "with good battery life", "for video editing",
        "for a small apartment", "for programming", "", "",
    ],
    "genre": [
        "horror", "sci-fi", "romance", "comedy", "fantasy", "mystery",
        "documentary", "thriller", "anime", "historical", "action",
    ],
    "media": ["movies", "books", "shows", "games", "songs", "podcasts"],
    "consume": ["watch", "read", "play", "listen to"],
    "liked": [
        "harry potter", "the office", "minecraft", "dune", "stranger things",
        "zelda", "the lord of the rings", "one piece", "friends",
        "the last movie I saw", "my favorite book",
    ],
    "hobby": [
        "cooking", "hiking", "gaming", "reading", "photography", "music",
        "gardening", "fitness", "painting", "coffee", "travel", "football",
    ],
    "occasion": [
        "a birthday", "christmas", "an anniversary", "graduation",
        "valentine's day", "a housewarming", "new year",
    ],
    "use": ["gaming", "coding", "school", "travel", "photography", "video editing", "music production"],
    "category": ["tech", "fashion", "music", "movies", "books", "games", "skincare"],
    "place": ["museum", "cafe", "park", "beach", "night market", "temple", "rooftop bar"],
    "qual2": ["fun", "relaxing", "short", "exciting", "light", "scary", "funny", "romantic"],
    "users": ["students", "designers", "programmers", "gamers", "photographers", "writers"],
    "course": [
        "python", "machine learning", "guitar", "drawing", "cooking",
        "japanese", "data science", "web development", "public speaking",
    ],
    "rtopic": ["history", "investing", "productivity", "space", "psychology", "startups", "ai", "nutrition"],
    "use2": ["budgeting", "studying", "meditation", "learning languages", "note taking", "tracking workouts"],

    # agent
    "when": [
        "tomorrow", "today", "next monday", "on friday", "at 3 pm",
        "this weekend", "next week", "tonight", "tomorrow morning",
        "after lunch",
    ],
    "time": ["7 pm", "noon", "8 am", "6:30 pm", "9 tonight"],
    "n": ["2", "3", "4", "5", "6"],
    "num": ["{d}{d}{d}{d}", "{d}{d}{d}{d}{d}", "{d}{d}{d}{d}{d}{d}"],
    "d": list("0123456789"),
    "sub": ["streaming", "music", "gym", "premium", "monthly", "yearly", "news"],
    "field": [
        "email address", "phone number", "shipping address", "billing address",
        "username", "profile picture", "delivery address", "payment method",
    ],
    "doc": ["invoice", "receipt", "report", "contract", "meeting notes", "slides", "quote"],
    "subject": [
        "the project", "the delay", "my order", "the meeting", "the payment",
        "tomorrow's plan", "the deadline",
    ],
    "product": [
        "phone case", "charger", "notebook", "water bottle", "usb cable",
        "mouse pad", "coffee beans", "screen protector",
    ],
    "bill": ["electricity", "phone", "internet", "water", "credit card"],
    "issue_noun": [
        "a broken screen", "the app crashing", "a missing package",
        "a wrong item", "a double charge", "a late delivery",
        "a login problem", "a damaged box",
    ],
    "issue_clause": [
        "my screen is broken", "the app keeps crashing",
        "my package never arrived", "I was charged twice",
        "the item is damaged", "I got the wrong size",
    ],
    "task": [
        "pay rent", "call the bank", "submit my homework", "buy groceries",
        "renew my passport", "water the plants", "send the report",
    ],
    "language": ["thai", "japanese", "spanish", "french", "chinese", "burmese"],
}


# ---------------------------------------------------------------------------
# Section 2: Templates for each label
# Each label mixes questions, commands and casual statements, and all three
# use "I" and "my", so the model cannot learn a shortcut from those words.
# ---------------------------------------------------------------------------
POLICY_TEMPLATES = [
    "what is your {ptopic} policy",
    "can you explain the {ptopic} policy",
    "how does {ptopic} work here",
    "what are the rules for {ptopic}",
    "is there a fee for {ptopic}",
    "where can I read the terms for {ptopic}",
    "what is the policy on {ptopic} during the holidays",
    "can I {pact} my {item} {cond}",
    "can I still {pact} my order {cond}",
    "am I allowed to {pact} an item {cond}",
    "is it possible to {pact} something {cond}",
    "how long do I have to {pact} my {item}",
    "what is the deadline to {pact} an order",
    "will I get a full refund {cond}",
    "do I get my money back {cond}",
    "how long does a refund take to reach my {payment}",
    "do I need the original receipt to {pact} something",
    "are opened items eligible for return",
    "who pays the return shipping cost",
    "is there a restocking fee on returned items",
    "does the warranty cover {damage}",
    "is {damage} covered under warranty",
    "how long is the warranty on a {item}",
    "does my {item} warranty still apply {cond}",
    "do you ship to {country}",
    "how much is shipping to {country}",
    "how long does delivery take to {country}",
    "is shipping free on orders over {amount} dollars",
    "what happens to my {data} if I {event}",
    "do you share my {data} with {third}",
    "how do you store my {data}",
    "is my {data} kept private",
    "what happens if I miss a {payment_event}",
    "are there late fees if I pay after the due date",
    "do you charge a cancellation fee",
    "what is the minimum age to open an account",
    "can I pay with a {payment}",
    "which payment methods do you accept",
    "do you offer price matching",
    "does my membership renew automatically",
    "what does the {plan} plan include",
    "can I share my account with {person}",
    "is a gift card refundable",
    "do gift cards expire",
    "what are the terms if I {event}",
    "can someone else pick up my order",
    "I want to know your {ptopic} policy",
    "I am not sure if I can {pact} my {item} {cond}",
]

RECOMMENDATION_TEMPLATES = [
    "recommend a {item} {qual}",
    "can you recommend a good {item} {qual}",
    "what {item} should I buy {qual}",
    "which {item} would you suggest {qual}",
    "I'm looking for a {item} {qual}",
    "I need a new {item} {qual} any suggestions",
    "what is the best {item} {qual}",
    "help me pick a {item} {qual}",
    "show me some top rated {item} options",
    "give me a few {item} ideas {qual}",
    "which is better for {use}, a {item} or a {item}",
    "should I get a {item} or a {item} {qual}",
    "what {item} do most {users} use",
    "suggest a gift for {person} who likes {hobby}",
    "what should I get {person} for {occasion}",
    "any gift ideas for {person}",
    "my budget is {amount} dollars what {item} would you pick",
    "what should I {consume} tonight",
    "recommend some {genre} {media}",
    "any good {genre} {media} you would suggest",
    "I liked {liked}, what else would I enjoy",
    "I just finished {liked} what should I {consume} next",
    "what are some {media} similar to {liked}",
    "pick something {qual2} for me to {consume}",
    "I want something {qual2} to {consume} this weekend",
    "what's trending in {category} this week",
    "suggest a {place} to visit in {city}",
    "where should I eat in {city}",
    "recommend a restaurant for {occasion}",
    "recommend a {course} course for beginners",
    "which {course} course should I take first",
    "recommend me a podcast about {rtopic}",
    "recommend a book about {rtopic}",
    "what are good apps for {use2}",
    "I'm into {hobby}, what would I like",
    "based on my history what {media} would I like",
]

AGENT_ACTIONS = [
    "cancel my order", "cancel order number {num}", "cancel my {sub} subscription",
    "cancel my booking for {when}",
    "book a table for {n} at {time}", "book a meeting with {person} {when}",
    "book a flight to {city} {when}", "book a hotel in {city} for {n} nights",
    "schedule a call with {person} {when}", "reschedule my appointment to {when}",
    "move my meeting to {when}",
    "send an email to {person} about {subject}", "email {person} the {doc}",
    "forward the {doc} to {person}", "send {person} a reminder about {subject}",
    "update my {field}", "change the {field} on my account",
    "reset my password", "unlock my account", "log me out of all devices",
    "delete my saved {payment}",
    "track my package", "track order number {num}", "check where my order is",
    "check the status of my refund",
    "add a {product} to my cart", "remove the {product} from my cart",
    "order another {product}", "reorder my last purchase",
    "buy the {product} in my wishlist",
    "pay my {bill} bill", "pay invoice {num}", "set up autopay for my {bill} bill",
    "process a refund for order {num}", "start a return for my {item}",
    "request an exchange for my {item}",
    "create a support ticket about {issue_noun}", "open a ticket because {issue_clause}",
    "report {issue_noun}",
    "remind me to {task} {when}", "set an alarm for {time}",
    "add {task} to my to do list",
    "turn on two factor authentication", "renew my membership",
    "upgrade my plan to {plan}", "downgrade my plan to {plan}",
    "pause my subscription for a month", "apply the discount code to my order",
    "change my delivery date to {when}", "deliver my order to my office instead",
    "transfer {amount} dollars to {person}", "download my invoice",
    "print my boarding pass", "generate a report of my spending",
    "summarize my unread emails", "translate this message into {language}",
]

AGENT_WRAPPERS = [
    "{act}", "please {act}", "can you {act}", "could you {act}",
    "{act} for me", "I need you to {act}", "I want you to {act}",
    "go ahead and {act}", "{act} right now", "{act} asap",
    "would you {act} for me", "I'd like you to {act}", "{act} please",
    "just {act}", "kindly {act}", "can you {act} {when}",
    "I don't have time, {act}", "{act} and let me know when it's done",
]


# ---------------------------------------------------------------------------
# Section 3: Helpers - slot filling and light noise
# ---------------------------------------------------------------------------
SLOT_PATTERN = re.compile(r"\{(\w+)\}")
PREFIXES = ["hey", "hi", "hello", "hey there", "excuse me", "quick question", "ok so", "um"]
SUFFIXES = ["please", "thanks", "thank you", "pls", "thx"]
QUESTION_STARTS = (
    "what", "how", "can", "could", "is", "are", "do", "does", "which",
    "where", "will", "who", "should", "would", "am", "any",
)


def fill(template, rng):
    """Replace every {slot} with a random word, repeating for nested slots."""
    while SLOT_PATTERN.search(template):
        template = SLOT_PATTERN.sub(lambda m: rng.choice(SLOTS[m.group(1)]), template)
    template = re.sub(r"\ba ([aeiou])", r"an \1", template)   # "a e-reader" -> "an e-reader"
    return " ".join(template.split())                           # remove double spaces


def add_typo(sentence, rng):
    """Swap or drop one letter in one longer word."""
    words = sentence.split()
    long_words = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not long_words:
        return sentence
    i = rng.choice(long_words)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    if rng.random() < 0.5:
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]   # swap two letters
    else:
        w = w[:j] + w[j + 1:]                      # drop one letter
    words[i] = w
    return " ".join(words)


def add_noise(sentence, rng):
    """Add a greeting, a polite ending, a question mark or a typo at random."""
    if rng.random() < 0.20:
        sentence = f"{rng.choice(PREFIXES)} {sentence}"
    if rng.random() < 0.15:
        sentence = f"{sentence} {rng.choice(SUFFIXES)}"
    if rng.random() < 0.10:
        sentence = add_typo(sentence, rng)
    words = sentence.split()
    if any(w in QUESTION_STARTS for w in words[:3]) and rng.random() < 0.5:
        sentence += "?"
    return sentence


def make_sentence(label, rng):
    """Create one raw sentence for the given label."""
    if label == "policy questions":
        template = rng.choice(POLICY_TEMPLATES)
    elif label == "recommendation system":
        template = rng.choice(RECOMMENDATION_TEMPLATES)
    else:
        wrapper = rng.choice(AGENT_WRAPPERS)
        template = wrapper.replace("{act}", rng.choice(AGENT_ACTIONS))
    return add_noise(fill(template, rng), rng)


# ---------------------------------------------------------------------------
# Section 4: Build the training data
# ---------------------------------------------------------------------------
def normalize(sentence):
    """Lowercase and strip punctuation, so near-identical sentences match."""
    return re.sub(r"[^\w\s]", "", sentence.lower()).strip()


def generate_data(seed=42, per_label=SAMPLES_PER_LABEL):
    """
    Create `per_label` unique sentences for each label, then shuffle.
    Sentences that also appear in get_unseen_data() are skipped.

    Returns:
        x : list[str]  sentences
        y : list[str]  labels (same order as x)
    """
    rng = random.Random(seed)
    unseen = {normalize(s) for s in get_unseen_data()[0]}
    seen = set()
    pairs = []

    for label in LABELS:
        count, attempts = 0, 0
        while count < per_label:
            attempts += 1
            if attempts > per_label * 200:
                raise RuntimeError(f"Not enough variety to make {per_label} '{label}' sentences")
            sentence = make_sentence(label, rng)
            key = normalize(sentence)
            if key in seen or key in unseen:
                continue
            seen.add(key)
            pairs.append((sentence, label))
            count += 1

    rng.shuffle(pairs)
    x = [sentence for sentence, _ in pairs]
    y = [label for _, label in pairs]
    return x, y


# ---------------------------------------------------------------------------
# Section 5: Hand-written sentences that are never used for training
# ---------------------------------------------------------------------------
def get_unseen_data():
    """Return (x, y) of hand-written sentences for a final check."""
    samples = {
        "policy questions": [
            "how many days do I have to send something back",
            "will I get my money back if the item arrives broken",
            "what happens to my personal information",
            "is international shipping allowed",
            "does the warranty cover water damage",
            "am I allowed to cancel after payment",
        ],
        "recommendation system": [
            "I am looking for a gift for my dad any ideas",
            "what should I watch tonight",
            "which one is better for gaming",
            "suggest something cheap but good",
            "I like science fiction what else would I enjoy",
            "pick a nice phone under 300 dollars",
        ],
        "agent": [
            "stop my subscription immediately",
            "email the invoice to my manager",
            "move my appointment to friday",
            "open a ticket about my broken screen",
            "order the same thing again for me",
            "change the phone number on my account",
        ],
    }
    x = [s for label in LABELS for s in samples[label]]
    y = [label for label in LABELS for _ in samples[label]]
    return x, y


# ---------------------------------------------------------------------------
# Section 6: Save to CSV so the data can be read or edited by hand
# ---------------------------------------------------------------------------
def save_csv(path="training_data.csv", seed=42):
    """Write the training data to a CSV file with columns: text, label."""
    x, y = generate_data(seed=seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(zip(x, y))
    return len(x)


if __name__ == "__main__":
    x, y = generate_data()
    print(f"Total samples: {len(x)}")
    for label in LABELS:
        print(f"  {label:<24} {y.count(label)}")
    print()
    for sentence, label in list(zip(x, y))[:10]:
        print(f"{label:<24} <- {sentence}")
    print(f"\nSaved {save_csv()} rows to training_data.csv")
