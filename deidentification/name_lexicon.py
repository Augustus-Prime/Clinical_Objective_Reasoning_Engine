"""Shared token safeguards for the current and shadow name-only filters."""

STOPWORDS = {
    "the", "and", "but", "for", "with", "from", "into", "about", "just",
    "you", "your", "yours", "they", "them", "their", "theirs",
    "she", "her", "hers", "him", "his", "this", "that", "these", "those",
    "one", "ones", "someone", "somebody", "anyone", "anybody", "everyone",
    "thank", "thanks", "number", "people", "person", "dude", "bro", "guys",
    "god", "mom", "mama", "mommy", "dad", "father", "mother", "grandpa",
    "kid", "kiddo", "child", "girl", "boy", "male", "female", "man", "woman",
    "undergrad", "smooth", "strong", "brilliant", "combo", "nice", "good",
    "great", "unbelievable", "effective", "secret", "version", "blank",
    "mine", "law", "chat", "dog", "ice", "raw",
}

ALLOWLIST = {
    "dr", "doctor", "prof", "professor", "mr", "mrs", "ms",
    "patient", "patients", "clinical", "medicine", "medical", "geriatrics",
    "anki", "anky", "physio", "sketchy", "lippincott", "truelearn", "uworld", "nbme",
    "gpt", "chatgpt", "orgo",
    "arginine", "doxycycline", "galactosemia", "dystrophin", "hexokinase",
    "myoglobin", "acetyl", "alpha", "beta", "kappa", "hypo", "macro",
    "kidney", "hypertonia", "acrocentric", "macrogloss", "microdanthia",
    "micronafia", "robertsonian", "robertsonia", "sonian", "degeorge", "digeorge",
    "kleinfelter", "klinefelter", "crudichut", "transkelo", "adonophage", "tomidate",
    "von", "pompe", "pompei", "pompeii", "gierke", "gerke", "goerke", "fierke",
    "durkhe", "dirkke", "anderson", "andersen", "cori", "corey", "mcardle",
    "hers", "herz", "tarui", "tari", "gaucher", "tay-sachs", "niemann-pick",
    "fabry", "hunter", "hurler", "angelman", "angelmane", "prader-willi",
    "prater", "rhett", "rett", "patau", "edwards", "down", "turner",
    "charcot-marie", "pierre", "robin", "wernicke", "korsakoff", "korsakov",
    "wernicke-korsakoff", "wernicke-korsakov", "pelagra", "pellagra", "menke",
    "menkes", "marfan", "willebrand", "becker", "beckers", "duchene", "duchenne",
    "gowers", "gower", "dower", "krebs", "parkinson", "alzheimer", "crohn",
    "graves", "hashimoto", "cushing", "addison", "hodgkin", "burkitt", "wilms",
    "ewing", "kawasaki", "barrett", "murphy", "mcburney", "babinski", "bell",
    "guillain", "barre", "huntington", "lou", "gehrig", "myasthenia", "gravis",
    "sjogren", "raynaud", "buerger", "takayasu", "wegener", "churg", "strauss",
    "henoch", "schonlein", "berger", "alport", "goodpasture", "fanconi",
    "bartter", "gitelman", "liddle", "wolff", "white", "brugadas", "brugada",
    "torsades", "de", "pointes",
}

# Keep ambiguous eponyms out so a medical surname can still be redacted as a person.
SHADOW_CLINICAL_ALLOWLIST = {"arginine"}
