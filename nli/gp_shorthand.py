"""
gp_shorthand.py

Expands GP/SOAP shorthand abbreviations in clinical note sentences before
they are passed to the NLI model. Reduces the lexical gap between patient
vernacular in the transcript facts and compressed clinical language in the
AI-generated note.

Primary source: NHS App abbreviation list
https://www.nhs.uk/nhs-app/help/abbreviations-commonly-found-in-medical-records/

Supplemented with SOAP section headers, GP consultation shorthand, and
clinical negation patterns not covered by the NHS list.

Usage:
    from gp_shorthand import expand_shorthand, expand_fact_list

    sentence = "O/e: NAD. Afebrile. Abd SNT."
    print(expand_shorthand(sentence))
    # -> "On examination: nothing abnormal discovered. no fever. Abd soft and non-tender."

Call expand_shorthand() on each note sentence after block2_note_splitter(),
before passing to block4_scoring_forward().
"""

import re

# ---------------------------------------------------------------------------
# LOOKUP TABLE
#
# All keys must be lowercase. The matching function lowercases input before
# lookup so case variants (Hx, HX, hx) all resolve correctly.
#
# Entries are grouped by category for maintainability.
# Longer/more-specific entries are matched first (the expand function sorts
# by descending key length before iterating).
#
# Source tags:
#   [NHS]  -- directly from the NHS App abbreviation list
#   [SOAP] -- SOAP/GP consultation convention not on NHS list
#   [CLIN] -- clinical term not on NHS list
# ---------------------------------------------------------------------------

GP_SHORTHAND = {

    # ------------------------------------------------------------------
    # SOAP section headers  [SOAP]
    # block2 strips most of these, but inline use still occurs
    # ------------------------------------------------------------------
    "p/c"         : "presenting complaint",          # NHS: p/c
    "c/o"         : "complains of",                  # SOAP
    "k/c/o"       : "known case of",                 # CLIN
    "c/c"         : "chief complaint",               # NHS: c/c
    "h/o"         : "history of",                    # NHS: h/o
    "hpc"         : "history of presenting complaint",
    "pmh"         : "past medical history",
    "pmhx"        : "past medical history",          # -x suffix variant
    "fh"          : "family history",
    "fhx"         : "family history",                # -x suffix variant
    "sh"          : "social history",
    "shx"         : "social history",                # -x suffix variant
    "dh"          : "drug history",
    "dhx"         : "drug history",                  # -x suffix variant
    "mh"          : "medication history",
    "mhx"         : "medication history",            # -x suffix variant
    "o/e"         : "on examination",                # NHS: o/e
    "ros"         : "review of systems",

    # ------------------------------------------------------------------
    # Dosing frequency  [NHS]
    # ------------------------------------------------------------------
    "b.d.s"       : "twice a day",
    "bds"         : "twice a day",
    "b.i.d."      : "twice a day",
    "bid"         : "twice a day",
    "bd"          : "twice a day",
    "t.d.s"       : "three times a day",
    "tds"         : "three times a day",
    "t.i.d."      : "three times a day",
    "tid"         : "three times a day",
    "q.d.s"       : "four times a day",
    "qds"         : "four times a day",
    "q.i.d"       : "four times a day",
    "qid"         : "four times a day",
    "o.d."        : "once a day",
    "od"          : "once a day",
    "nocte"       : "every night",                   # NHS: nocte
    "q.d."        : "every day",
    "qd"          : "every day",
    "q.o.d."      : "every other day",
    "qod"         : "every other day",
    "p.r.n."      : "as needed",
    "prn"         : "as needed",                     # NHS: p.r.n.
    "stat."       : "immediately",                   # NHS: stat.
    "stat"        : "immediately",
    "u.d."        : "as directed",                   # NHS: u.d.
    "ud"          : "as directed",
    "a.c."        : "before meals",                  # NHS: a.c.
    "p.c."        : "after food",                    # NHS: p.c.

    # ------------------------------------------------------------------
    # Route of administration  [NHS]
    # ------------------------------------------------------------------
    "p.o."        : "orally",
    "po"          : "orally",                        # NHS: p.o.
    "p.r."        : "rectally",
    "pr"          : "rectally",                      # NHS: p.r.
    "i.m."        : "injection into a muscle",
    "im"          : "injection into a muscle",       # NHS: i.m.
    "i.v."        : "injection into a vein",
    "iv"          : "injection into a vein",         # NHS: i.v.
    "s.c."        : "injection under the skin",
    "sc"          : "injection under the skin",      # NHS: s.c.

    # ------------------------------------------------------------------
    # Investigations and results  [NHS]
    # ------------------------------------------------------------------
    "fbc"         : "full blood count",              # NHS
    "lft"         : "liver function test",           # NHS
    "tft"         : "thyroid function test",         # NHS
    "u&e"         : "urea and electrolytes",         # NHS
    "esr"         : "erythrocyte sedimentation rate",# NHS
    "inr"         : "international normalised ratio", # NHS
    "ptt"         : "partial thromboplastin time",   # NHS
    "aptt"        : "activated partial thromboplastin time", # NHS
    "ecg"         : "electrocardiogram",             # NHS
    "eeg"         : "electroencephalogram",          # NHS
    "cxr"         : "chest x-ray",                   # NHS
    "mri"         : "magnetic resonance imaging",    # NHS
    "fobt"        : "faecal occult blood test",      # NHS
    "fit"         : "faecal immunochemical test",    # NHS
    "msu"         : "mid-stream urine sample",       # NHS
    "csu"         : "catheter stream urine sample",  # NHS
    "emu"         : "early morning urine sample",    # NHS
    "csf"         : "cerebrospinal fluid",           # NHS

    # ------------------------------------------------------------------
    # Diagnoses and conditions  [NHS + CLIN]
    # ------------------------------------------------------------------
    "af"          : "atrial fibrillation",           # NHS
    "htn"         : "hypertension",                  # CLIN
    "dm"          : "diabetes mellitus",             # CLIN
    "t2dm"        : "type 2 diabetes mellitus",      # CLIN
    "t1dm"        : "type 1 diabetes mellitus",      # CLIN
    "ihd"         : "ischaemic heart disease",       # CLIN
    "copd"        : "chronic obstructive pulmonary disease", # CLIN
    "dvt"         : "deep vein thrombosis",          # NHS
    "vte"         : "venous thromboembolism",        # NHS
    "uti"         : "urinary tract infection",       # NHS
    "urti"        : "upper respiratory tract infection", # CLIN
    "lrti"        : "lower respiratory tract infection", # CLIN
    "stemi"       : "ST-segment elevation myocardial infarction", # NHS
    "rta"         : "road traffic accident",         # NHS
    "nai"         : "non-accidental injury",         # NHS
    "mrsa"        : "methicillin-resistant staphylococcus aureus", # NHS
    "nsaid"       : "non-steroidal anti-inflammatory drug", # NHS
    "nof"         : "neck of femur",                 # NHS
    "sob"         : "shortness of breath",           # CLIN
    "doe"         : "breathlessness on exertion",    # CLIN
    "cp"          : "chest pain",                    # CLIN
    "lbp"         : "lower back pain",               # CLIN
    "lif"         : "left iliac fossa",              # CLIN
    "rif"         : "right iliac fossa",             # CLIN
    "gi"          : "gastrointestinal",              # CLIN
    "gu"          : "genitourinary",                 # CLIN
    "ent"         : "ear nose and throat",           # CLIN
    "msk"         : "musculoskeletal",               # CLIN
    "cvs"         : "cardiovascular system",         # CLIN
    "cns"         : "central nervous system",        # CLIN
    "hrt"         : "hormone replacement therapy",   # NHS

    # ------------------------------------------------------------------
    # Vital signs and examination  [CLIN]
    # ------------------------------------------------------------------
    "bp"          : "blood pressure",                # NHS
    "bmi"         : "body mass index",               # NHS
    "hb"          : "haemoglobin",                   # NHS
    "hdl"         : "high-density lipoprotein",      # NHS
    "ldl"         : "low-density lipoprotein",       # NHS
    "vldl"        : "very-low density lipoprotein",  # NHS
    "hr"          : "heart rate",                    # CLIN
    "rr"          : "respiratory rate",              # CLIN
    "tpr"         : "temperature pulse and respiration", # NHS
    "cvp"         : "central venous pressure",       # NHS
    "afebrile"    : "no fever",                      # CLIN
    "apyrexial"   : "no fever",                      # CLIN
    "pyrexial"    : "feverish",                      # CLIN
    "febrile"     : "feverish",                      # CLIN
    "tachycardic" : "heart rate elevated",           # CLIN
    "bradycardic" : "heart rate low",                # CLIN
    "tachypnoeic" : "breathing rate elevated",       # CLIN
    "normotensive": "blood pressure normal",         # CLIN
    "hypertensive": "blood pressure elevated",       # CLIN
    "hypotensive" : "blood pressure low",            # CLIN
    "sats"        : "oxygen saturation",             # CLIN
    "nad"         : "nothing abnormal discovered",   # NHS
    "snt"         : "soft and non-tender",           # CLIN
    "nd"          : "non-distended",                 # CLIN
    "nt"          : "non-tender",                    # CLIN

    # ------------------------------------------------------------------
    # Management and treatment  [NHS + CLIN]
    # ------------------------------------------------------------------
    "rx"          : "treatment",                     # NHS
    "dx"          : "diagnosis",                     # NHS
    "ix"          : "investigations",                # NHS
    "mx"          : "management",                    # CLIN
    "tx"          : "treatment",                     # CLIN
    "px"          : "prognosis",                     # CLIN
    "hx"          : "history",                       # NHS: Hx
    "wt"          : "weight",                        # NHS
    "ht"          : "height",                        # NHS
    "lmp"         : "last menstrual period",         # NHS
    "abx"         : "antibiotics",                   # CLIN
    "otc"         : "over the counter",              # CLIN
    "nbm"         : "nil by mouth",                  # NHS
    "tpn"         : "total parenteral nutrition",    # NHS
    "ivi"         : "intravenous infusion",          # NHS
    "la"          : "local anaesthetic",             # NHS
    "ga"          : "general anaesthetic",           # NHS

    # ------------------------------------------------------------------
    # Referral and follow-up  [CLIN]
    # ------------------------------------------------------------------
    "f/u"         : "follow up",
    "fu"          : "follow up",
    "r/v"         : "review",
    "rv"          : "review",
    "ref"         : "referral",
    "tci"         : "to come in",                    # NHS
    "tta"         : "to take away",                  # NHS
    "tto"         : "to take out",                   # NHS
    "ucc"         : "urgent care centre",            # NHS
    "ed"          : "emergency department",          # NHS
    "a&e"         : "accident and emergency",        # NHS

    # ------------------------------------------------------------------
    # Negation and allergy shorthand  [CLIN]
    # ------------------------------------------------------------------
    "nkda"        : "no known drug allergies",
    "nka"         : "no known allergies",
    "dnacpr"      : "do not attempt cardiopulmonary resuscitation", # NHS
    "dnar"        : "do not attempt resuscitation",  # NHS
    "dnr"         : "do not resuscitate",            # NHS

    # ------------------------------------------------------------------
    # Social history  [CLIN]
    # ------------------------------------------------------------------
    "etoh"        : "alcohol",
    "ivdu"        : "intravenous drug use",

    # ------------------------------------------------------------------
    # Patient-history shorthand found in the PriMock gold annotations  [CLIN]
    # ------------------------------------------------------------------
    "e&d"         : "eating and drinking",
    "si"          : "sexual intercourse",            # context: gynae/sexual hx
    "pu"          : "passing urine",

    # ------------------------------------------------------------------
    # Misc units and common words  [CLIN]
    # ------------------------------------------------------------------
    "approx"      : "approximately",
    "bilat"       : "bilateral",
    "unilat"      : "unilateral",
    "wks"         : "weeks",
    "mths"        : "months",
    "yrs"         : "years",
    "yr"          : "year",
    "wk"          : "week",
    "mth"         : "month",
}

# ---------------------------------------------------------------------------
# Short abbreviations that need strict word-boundary matching to avoid
# clobbering real words (e.g. "iv" inside "live", "pr" inside "primary").
# These are handled in a separate pass with \b anchors.
# ---------------------------------------------------------------------------
WORD_BOUNDARY_ONLY = {
    "bd", "od", "pr", "po", "im", "iv", "sc", "rv", "fu",
    "ed", "la", "ga", "nd", "nt", "hr", "bp", "rr", "hb",
    "ht", "wt", "fh", "sh", "dh", "mh", "ud",
}


def expand_shorthand(text: str) -> str:
    """
    Expands GP shorthand abbreviations in a single string.

    Steps:
    1. Regex substitutions for slash-notation time expressions.
    2. Long abbreviations (3+ chars, not in WORD_BOUNDARY_ONLY):
       case-insensitive, non-alpha boundary matching.
    3. Short/ambiguous abbreviations (2 chars or in WORD_BOUNDARY_ONLY):
       strict word-boundary matching.
    4. Restore sentence capitalisation.
    """

    # Step 1: slash-notation time expressions
    text = re.sub(r"(\d+)\s*/\s*52", r"\1 weeks",  text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s*/\s*12", r"\1 months", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s*/\s*7",  r"\1 days",   text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s*/\s*24", r"\1 hours",  text, flags=re.IGNORECASE)

    # Step 2: longer abbreviations -- non-alpha boundary, case-insensitive
    for abbr, expansion in sorted(GP_SHORTHAND.items(),
                                   key=lambda x: -len(x[0])):
        if abbr in WORD_BOUNDARY_ONLY or len(abbr) < 3:
            continue
        pattern = r"(?<![A-Za-z])" + re.escape(abbr) + r"(?![A-Za-z])"
        text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)

    # Step 3: short/ambiguous -- strict word boundary
    for abbr in sorted(WORD_BOUNDARY_ONLY, key=lambda x: -len(x)):
        expansion = GP_SHORTHAND.get(abbr)
        if expansion is None:
            continue
        pattern = r"\b" + re.escape(abbr) + r"\b"
        text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)

    # Also handle 2-char entries NOT in WORD_BOUNDARY_ONLY via word boundary
    for abbr, expansion in sorted(GP_SHORTHAND.items(),
                                   key=lambda x: -len(x[0])):
        if abbr in WORD_BOUNDARY_ONLY or len(abbr) != 2:
            continue
        pattern = r"\b" + re.escape(abbr) + r"\b"
        text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)

    # Step 4: restore sentence capitalisation
    if text:
        text = text[0].upper() + text[1:]

    return text


def expand_fact_list(facts: list) -> list:
    """
    Runs expand_shorthand over the 'fact' field of every item in the
    fact list produced by block1_planner. Returns a new list; does not
    mutate the input.

    Use this when facts contain shorthand (less common, since block1 uses
    an LLM that tends to write plain English, but worth running as a
    safety net).
    """
    expanded = []
    for item in facts:
        new_item = dict(item)
        new_item["fact"] = expand_shorthand(item["fact"])
        expanded.append(new_item)
    return expanded


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_cases = [
        # Should be NO CHANGE -- your current output sentences are already
        # plain English and this confirms the expander does not corrupt them
        ("plain: diarrhea sentence",
         "3 days loose watery diarrhea, 6-7 times daily."),
        ("plain: fever sentence",
         "Fever noted at symptom onset 3-4 days ago, currently denies fever but feels weak and shaky."),
        ("plain: asthma sentence",
         "Asthma - well controlled on inhaler."),
        ("plain: non-smoker",
         "Non-smoker."),

        # Should CHANGE -- shorthand-heavy notes
        ("nhs: o/e nad afebrile",
         "O/e: NAD. Afebrile. Abd SNT."),
        ("nhs: c/o sob",
         "C/o SOB and CP for 3/7."),
        ("nhs: nkda pmh",
         "No h/o DM or HTN. NKDA."),
        ("nhs: hx urti rx abx od",
         "Hx of URTI 2/52 ago. Rx: abx OD for 5/7."),
        ("nhs: f/u",
         "F/u in 2/52 if no improvement."),
        ("nhs: bp hr afebrile",
         "Patient afebrile, BP and HR normal."),
        ("nhs: d+v pr",
         "D+V for 2 days. No blood PR."),
        ("nhs: ix stool",
         "Ix: stool sample sent."),
        ("nhs: mx otc prn",
         "Mx: conservative. Adequate hydration. OTC analgesia prn."),
        ("nhs: bd tds qds",
         "Amoxicillin 500mg tds for 5/7. Ibuprofen 400mg bd prn. Paracetamol qds."),
        ("nhs: bmi wt ht",
         "BMI 24. Wt 72kg. Ht 175cm."),
        ("nhs: lmp",
         "LMP 2 weeks ago, regular cycle."),
        ("nhs: etoh ivdu",
         "Denies EtOH and IVDU."),
    ]

    print("=== GP Shorthand Expansion Smoke Test ===\n")
    changed = 0
    unchanged = 0
    for label, original in test_cases:
        expanded = expand_shorthand(original)
        tag = "CHANGED  " if expanded != original else "NO CHANGE"
        if expanded != original:
            changed += 1
        else:
            unchanged += 1
        print(f"[{tag}] {label}")
        if expanded != original:
            print(f"  IN:  {original}")
            print(f"  OUT: {expanded}")
        print()

    print(f"Summary: {changed} changed, {unchanged} unchanged out of {len(test_cases)} cases.")
