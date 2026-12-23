import difflib
import re

# Known medical and multilingual terms used as targets when fixing spelling typos.
VOCAB = [
    "dengue", "chikungunya", "measles", "chickenpox", "typhus", "scrub",
    "viral", "fever", "rash", "eruptions", "jwara", "masurika",
    "visphota", "romantika", "judri", "hasba", "suram", "humma",
    "raktapitta", "raktasrava", "nazf-ud-dam", "haemorrhagic",
    "hemorrhagic", "severe", "leptospirosis", "malaria", "thrombocytopenia",
    "complications", "bleeding", "atisara",
    "pravahika", "visuchika", "chardi", "kazhichal", "ishaal", "haiza",
    "diarrhoea", "diarrhoeal", "gastroenteritis",
    "dysentery", "cholera", "typhoid", "hepatitis", "poisoning", "vomiting",
    "loose", "stools", "motions", "influenza",
    "covid-19", "respiratory", "bronchitis", "pneumonia", "pratishyaya",
    "nazla", "zukam", "irumal", "su'aal", "kasa", "cough",
    "tuberculosis", "aspiration", "asthma", "pharyngitis", "dermatitis",
    "urticaria", "urinary", "allergy", "allergic",
    "infection", "illness", "disease", "acute", "upper", "tract", "cold",
    "hypertension", "diabetes", "headache", "anaemia",
    "injury", "conjunctivitis", "osteoarthritis", "hypothyroidism",
    "gastritis", "rhinitis",
]

# A set makes exact word lookups O(1) instead of scanning the full list each time.
VOCAB_SET = set(VOCAB)

# Precompiled pattern keeps letters, digits, apostrophes, hyphens, and spaces
# so compound/transliterated terms like "nazf-ud-dam" and "su'aal" stay intact.
NON_ALLOWED_CHARS = re.compile(r"[^a-z0-9'\- ]")


def normalise(text) -> str:
    """Clean a diagnosis string and repair close typos against VOCAB."""
    # Missing CSV values arrive as NaN or None; return empty text instead of failing.
    if not isinstance(text, str):
        return ""

    # Lowercase and replace punctuation with spaces so words can be checked cleanly.
    cleaned = NON_ALLOWED_CHARS.sub(" ", text.lower())

    normalised_words = []
    for word in cleaned.split():
        # Skip short words to avoid accidental fuzzy matches, and skip known words
        # so exact terms are never rewritten.
        if len(word) >= 4 and word not in VOCAB_SET:
            matches = difflib.get_close_matches(word, VOCAB, n=1, cutoff=0.8)
            if matches:
                word = matches[0]
        normalised_words.append(word)

    # Collapse any extra whitespace left by punctuation removal into single spaces.
    return " ".join(normalised_words)


def normalise_unique(series):
    """Normalise only unique values in a pandas Series, then map back to all rows."""
    # Fuzzy matching with difflib is slow, so run it once per distinct value
    # instead of repeating the same work across tens of thousands of rows.
    unique_values = series.unique()
    lookup = {value: normalise(value) for value in unique_values}

    # Map results back onto the original Series index and replace unmapped NaNs with "".
    return series.map(lookup).fillna("")


# ICD-10 letter and numeric range rules for each syndrome (inclusive bounds).
ICD_RANGES = {
    "AFIH": [
        ("A", 91, 91), ("A", 27, 27), ("B", 50, 54), ("D", 69, 69), ("A", 99, 99),
    ],
    "AFIR": [
        ("A", 90, 90), ("A", 92, 92), ("B", 5, 5), ("B", 1, 1), ("B", 6, 6), ("A", 75, 75),
    ],
    "ENTERIC": [
        ("A", 0, 9), ("B", 15, 15), ("B", 17, 17), ("R", 19, 19), ("K", 52, 52),
    ],
    "ILI": [
        ("J", 9, 11), ("J", 6, 6), ("J", 20, 20), ("J", 18, 18), ("J", 22, 22), ("U", 7, 7),
    ],
}

# Codes representing unspecified fever or viral illness are grouped separately.
VAGUE_CODES = {("R", 50), ("B", 34)}

# Extract the leading letter and first 1-2 digits while ignoring decimals like ".9".
ICD_CODE_PATTERN = re.compile(r"^([A-Za-z])(\d{1,2})")


def icd_class(code) -> str | None:
    """Classify an ICD-10 code into a syndrome, VAGUE, NONE, or None if invalid."""
    # Missing or blank inputs have no ICD-10 code to evaluate.
    if not isinstance(code, str) or not code.strip():
        return None

    # Parse only the category letter and main number so sub-codes share the same rule.
    match = ICD_CODE_PATTERN.match(code.strip())
    if not match:
        return None

    letter = match.group(1).upper()
    number = int(match.group(2))

    # Flag non-specific codes first so downstream logic can handle them separately.
    if (letter, number) in VAGUE_CODES:
        return "VAGUE"

    # Check each syndrome's inclusive numeric ranges to find a matching category.
    for syndrome, ranges in ICD_RANGES.items():
        for range_letter, low, high in ranges:
            if letter == range_letter and low <= number <= high:
                return syndrome

    # Valid ICD-10 code that does not belong to any tracked syndrome.
    return "NONE"


# Regex keyword lists matched anywhere inside already-normalised diagnosis text.
EXCL_KW = [
    r"\btb\b", "tubercul", "copd", "aspirat", "asthma", "shwasa", "zeeq",
    "pharyng", "dermat", "urticar", "drug rash", "urinary", r"\buti\b",
    "skin infection", "skin allergy", "vicharchika", "allerg",
]

AFIH_KW = [
    "haemorrh", "hemorrh", "bleed", "raktapitta", "raktasrava", "nazf",
    "thrombocytop", "lepto", "malaria", "severe dengue", "complication",
]

RASH_KW = [
    "rash", "eruption", "masurika", "visphota", "romantika", "judri",
    "hasba", "measles", "chickenpox", "chicken pox", "dengue",
    "chikungunya", "typhus",
]

ENTERIC_KW = [
    "atisara", "pravahika", "visuchika", "chardi", "kazhichal", "ishaal",
    r"\bqai\b", "haiza", "diarrh", "loose", "gastroenteritis", "dysentery",
    "cholera", "typhoid", "hepatitis", "food poisoning", "vomit",
]

ILI_DIRECT = [
    "influenza", "covid", "upper respiratory", "bronchitis", "pneumonia",
]

ILI_NEEDS_FEVER = [
    "pratishyaya", "nazla", "zukam", r"\bcold\b", r"\bkasa\b", r"su'?aal",
    "irumal", "cough",
]

FEVER_WORDS = [
    "jwara", "suram", "humma", "fever", "pyrexia",
]


def has_any(text: str, patterns: list[str]) -> bool:
    """Return True if any regex pattern matches anywhere in text."""
    # re.search finds partial or multi-word phrases anywhere in the diagnosis.
    return any(re.search(pattern, text) for pattern in patterns)


def text_class(text: str) -> str | None:
    """Classify already-normalised diagnosis text using priority-ordered rules."""
    # Empty or non-string input has no diagnosis text to match.
    if not isinstance(text, str) or not text:
        return None

    # Check exclusions first so phrases like "drug rash" or "tb" are never
    # miscounted as outbreak syndromes.
    if has_any(text, EXCL_KW):
        return "EXCL"

    # Check severe/haemorrhagic terms before RASH_KW so "severe dengue" and
    # "dengue haemorrhagic fever" escalate to AFIH instead of staying AFIR.
    if has_any(text, AFIH_KW):
        return "AFIH"

    # Uncomplicated dengue/rash terms map to acute febrile illness with rash.
    if has_any(text, RASH_KW):
        return "AFIR"

    # Diarrhoeal, vomiting, and GI infection terms map to ENTERIC.
    if has_any(text, ENTERIC_KW):
        return "ENTERIC"

    # Specific respiratory diagnoses qualify as ILI even without mentioning fever.
    if has_any(text, ILI_DIRECT):
        return "ILI"

    # Check fever words once because both remaining rules depend on them.
    has_fever = has_any(text, FEVER_WORDS)

    # Mild symptoms like cough or cold only count as ILI when paired with fever.
    if has_fever and has_any(text, ILI_NEEDS_FEVER):
        return "ILI"

    # Standalone fever terms are flagged as "FEVER" when no specific syndrome matches.
    if has_fever:
        return "FEVER"

    # No tracked syndrome keyword matched.
    return None


import numpy as np
import pandas as pd

# Syndromes tracked by both ICD-10 rules and keyword rules.
TRACKED_SYNDROMES = {"AFIR", "AFIH", "ENTERIC", "ILI"}


def _classify_pair(text: str, code: str) -> tuple[str, bool]:
    """Combine ICD-10 and text rules once for a single (text_norm, diagnosis_code) pair."""
    ic = icd_class(code)
    tx = text_class(text)

    # Exclusions override everything so conditions like "drug rash" stay NONE.
    if tx == "EXCL":
        return ("NONE", True)

    # Specific syndrome ICD codes are trusted; text can still escalate AFIR to AFIH.
    if ic in TRACKED_SYNDROMES:
        if ic == "AFIR" and tx == "AFIH":
            return ("AFIH", True)
        return (ic, True)

    # A valid non-syndrome ICD code (e.g. I10 hypertension) rules out a syndrome.
    if ic == "NONE":
        return ("NONE", True)

    # When ICD code is missing or vague, trust a specific syndrome from the text.
    if tx in TRACKED_SYNDROMES:
        return (tx, True)

    # Unspecified fever text or vague ICD code waits for symptom rules (marked uncertain).
    if tx == "FEVER" or ic == "VAGUE":
        return ("VAGUE", False)

    # Neither ICD code nor text indicates a tracked syndrome.
    return ("NONE", True)


def map_syndromes(df: pd.DataFrame) -> pd.DataFrame:
    """Assign normalised text, rule-based syndrome, and confidence without mutating df."""
    # Work on a copy so the caller's cleaned DataFrame stays untouched.
    result = df.copy()

    # Step A: normalise only unique diagnosis strings to avoid slow repeated fuzzy matching.
    result["text_norm"] = normalise_unique(result["diagnosis_text"])

    # Step B: classify each unique (text_norm, diagnosis_code) pair once, then map back.
    # Replace missing codes with "" only in the lookup key because NaN != NaN in Python dicts.
    code_keys = result["diagnosis_code"].fillna("").astype(str)
    unique_pairs = (
        pd.DataFrame({"text_norm": result["text_norm"], "code_key": code_keys})
        .drop_duplicates()
    )

    syndrome_lookup = {}
    confident_lookup = {}
    for text, code in zip(unique_pairs["text_norm"], unique_pairs["code_key"]):
        syndrome, is_confident = _classify_pair(text, code)
        syndrome_lookup[(text, code)] = syndrome
        confident_lookup[(text, code)] = is_confident

    pair_keys = list(zip(result["text_norm"], code_keys))
    # Use object dtype so string assignments never truncate longer names like "ENTERIC".
    base_syndrome = np.array([syndrome_lookup[key] for key in pair_keys], dtype=object)
    confident = np.array([confident_lookup[key] for key in pair_keys], dtype=bool)

    # Step C: apply vectorised symptom rules. Coercing to numeric makes blank/NaN values
    # compare as False so missing symptoms are never treated as recorded "1" or low platelets.
    bleeding = pd.to_numeric(result["bleeding"], errors="coerce").to_numpy() == 1
    rash = pd.to_numeric(result["rash"], errors="coerce").to_numpy() == 1
    diarrhoea = (
        pd.to_numeric(result["diarrhoea_or_vomiting"], errors="coerce").to_numpy() == 1
    )
    cough = pd.to_numeric(result["cough"], errors="coerce").to_numpy() == 1
    platelets = pd.to_numeric(result["platelet_count"], errors="coerce").to_numpy()
    low_platelet = platelets < 100000
    severe_flag = bleeding | low_platelet

    # Escalate AFIR rows to AFIH when bleeding or low platelets are recorded.
    final_syndrome = np.where(
        (base_syndrome == "AFIR") & severe_flag,
        "AFIH",
        base_syndrome,
    )

    # Resolve VAGUE rows using recorded symptoms in priority order.
    vague_resolved = np.select(
        [severe_flag, rash, diarrhoea, cough],
        ["AFIH", "AFIR", "ENTERIC", "ILI"],
        default="NONE",
    )
    final_syndrome = np.where(base_syndrome == "VAGUE", vague_resolved, final_syndrome)

    # Keep confident=False for every row that entered Step C as "VAGUE".
    result["rule_syndrome"] = pd.Series(
        final_syndrome, index=result.index, dtype="string"
    )
    result["confident"] = pd.Series(confident, index=result.index, dtype=bool)

    return result
