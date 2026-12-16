"""
This file extracts the clinical facts from the transcripts. Both methods: Agentic AI and NLI will use this file result as an input for their method.
This aims to establish a fair line of comparison when extracting conclusions, as the differences in model performance can be attributed to the model architecture rather than to a different input.
This avoids distinctions in the data to propagate down the pipeline.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from dotenv import load_dotenv
from openai import OpenAI
from fact_extraction.noise_filter import load_noise_phrases

load_dotenv()

base = os.path.dirname(os.path.abspath(__file__))          # .../fact_extraction
project_root = os.path.dirname(base)                        # repo root

# Saved fact lists (one JSON-per-consultation, produced by the extraction step).
# NOTE: v2 uses its OWN directory so it never overwrites the v1 facts.
FACTS_DIR = os.path.join(base, "results_indiviudal_facts_v2")

# Joined consultation transcripts (doctor + patient turns merged).
TRANSCRIPTS_DIR = os.path.join(project_root, "primock57", "output", "joined_transcripts")


NOTESET = "c2r" # this line changes depending on the model we are running

if NOTESET == "c2r":
    AI_NOTES_DIR = os.path.join(project_root, "ai_reports", "c2r", "cleaned")
elif NOTESET == "model_8":
    AI_NOTES_DIR = os.path.join(project_root, "ai_reports", "primock", "model_8")
elif NOTESET == "model_5":
    AI_NOTES_DIR = os.path.join(project_root, "ai_reports", "primock", "model_5")
else:
    raise ValueError(f"Unknown NOTESET: {NOTESET!r} (use 'c2r', 'model_8', or 'model_5')")

# This project uses Nebula as an API LLM access. This platform has been provided by Vrije University, giving access Tuesday 2nd June 2026.
NEBULA_BASE_URL = "https://nebula.cs.vu.nl/api/"
NEBULA_API_KEY = os.getenv("NEBULA_API_KEY")
NEBULA = OpenAI(base_url=NEBULA_BASE_URL, api_key=NEBULA_API_KEY, timeout=300.0, max_retries=5)
NEBULA_MODEL = "FAST.gpt-oss:120b"


def read_transcript(n: int) -> str:
    """
    This function reads the consultation transcripts.
    Input: consultation number
    Output: read transcript
    """

    path = os.path.join(TRANSCRIPTS_DIR, f"consultation_{n}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_ai_note(n: int) -> str:
    """
    Similarly to read_transcript function, this function reads the AI report of the consult.
    Input: consultation number
    Output: read AI report
    """

    path = os.path.join(AI_NOTES_DIR, f"consultation_{n}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_facts(transcript: str) -> list:
    """
    This function is an LLM call. It reads the full doctor-patient dialogue and returns a list of atomic clinical facts originated from the patient response.
    Each fact is paired with the transcript span it was drawn from so as to keep track of the fact modification.
    Input: transcript string.
    Output: list of fact dicts ({fact, transcript_span, is_uncertainty_fact}).
    """
    noise_phrases = load_noise_phrases()
    noise_block = "\n".join(f"- {p}" for p in noise_phrases)

    planner_system_prompt = f"""You are a clinical information extractor. Your task is to extract atomic clinical facts about the patient from a GP consultation transcript.

    You will receive the full doctor-patient dialogue. Patient replies often only make sense in the context of the doctor's preceding question, so use the doctor's turns as context - but only extract facts that originate from the patient.

    Output a JSON array of objects. Each object must have exactly these fields:
    - "fact": a clean, third-person clinical statement. No filler words ("um", "yeah", "like"), no first-person voice, one atomic claim per fact.
    - "transcript_span": the raw quote from the transcript the fact is drawn from. May span multiple turns if the meaning requires it.
    - "is_uncertainty_fact": true ONLY if this fact represents a vague or non-definitive patient answer to a clinical question - i.e. the patient said "don't know", "not sure", "maybe", "I think so", or similar non-committal language and the fact captures that uncertainty. Otherwise false. This flag is used downstream to track how the note handled uncertain exchanges. Set to false for definitive yes/no answers (e.g. "Patient denies fever"), positive statements (e.g. "Patient has a headache"), and clear factual claims even if hedged with mild qualifiers like "I think it started Tuesday" (the time claim is still definitive).

    Rules:
    1. Break compound utterances into separate atomic facts.
    Example: "loose watery stool, going to the toilet quite often, and some pain in my lower stomach" -> three facts: stool consistency, stool frequency, abdominal pain location.
    This applies to LISTS in a single answer too: "no chest pain, shortness of breath, headache, or palpitations" -> four separate denial facts, not one.

    2. Combine facts split across turns into one when the meaning requires context from both.
    Example:
        Doctor: "How many times a day are you going?"
        Patient: "Six or seven times a day."
    -> one fact: "Patient passes stool 6-7 times per day."

    3. KEEP negations as explicit facts. These are clinically critical and
    easy to miss. Pertinent negatives you must always extract when stated by
    the patient (whether in long form or as a short "no"):
        - denial of associated symptoms (no fever, no sweats / night sweats, no chills, no chest pain, no weight loss)
        - denial of bleeding (no blood in stool, vomit, or urine)
        - denial of pain radiation, denial of triggers
        - denial of other past medical history, surgeries, or conditions
        - denial of smoking, alcohol, or drug use
        - denial of allergies, denial of other current medications
    Example facts: "No blood in stool", "Patient does not drink alcohol", "Patient is not currently feverish", "Patient denies night sweats".

    4. ALWAYS EXTRACT THE STANDARD HISTORY, positive OR negative. GP consultations
    end with history-taking; these items are the most-omitted in notes and must each
    be captured as their own atomic fact whenever the patient states them:
        (a) ALLERGIES - every allergy with the substance and reaction if given. When
            the patient denies allergies, extract it explicitly:
            "Patient has no known drug allergies." (NKDA)
        (b) MEDICATIONS - one fact PER named drug the patient takes or has taken,
            including dose / frequency / "as needed (prn)" if stated. Never collapse a
            list into "patient takes several medications".
            Example: "metformin and lisinopril" -> two facts, one per drug.
        (c) PAST MEDICAL HISTORY - each named pre-existing condition, past illness, or
            operation (e.g. hypertension, IBS, eczema, hayfever, heartburn), one fact each.
        (d) FAMILY HISTORY - any condition in a named relative (e.g. "father had a
            heart attack", "mother has hayfever"), and explicit denials ("no family
            history of clots").
        (e) SOCIAL HISTORY - occupation, living situation (who they live with), smoking
            status, alcohol use, and recreational drug use.
        (f) OBSTETRIC / GYNAE when raised - last menstrual period, contraception,
            pregnancy status, sexual activity.
    A clearly-stated POSITIVE allergy, medication, or condition must never be dropped.

    5. SHORT PATIENT ANSWERS ARE FACTS - including vague ones.

    (a) Definitive yes/no replies. A reply like "No", "Uh, no", "Yes", "Yep" is a fact when it answers a specific clinical question from the doctor. Build the fact from the doctor's question.
    Example:
        Doctor: "Any other symptoms like sweating, or night sweats?"
        Patient: "Uh, no."
    -> Fact: "Patient denies sweating and night sweats."
    Example:
        Doctor: "You don't have any other tummy or bowel problems I should be aware of?"
        Patient: "No."
    -> Fact: "Patient denies other gastrointestinal or bowel problems."
    Example:
        Doctor: "Any allergies?"
        Patient: "No."
    -> Fact: "Patient denies allergies."
    Do this even when the doctor asks several questions in one turn - construct one fact per question that the patient's reply applies to.

    (b) Vague or non-definitive replies are ALSO facts. A reply like "Don't know", "Not sure", "Maybe", "I think so", or any non-committal answer to a clinical question is a fact in its own right - the exchange happened and is part of the consultation record. Format these as "Patient was unable to characterise X" or "Patient is unsure about Y", and preserve a short verbatim snippet of the patient's words in the fact when useful.
    Example:
        Doctor: "Did the pain come on quite suddenly, or was it more of a gradual build-up?"
        Patient: "Don't know, really. It just happened."
    -> Fact: "Patient was unable to characterise the onset of the headache; describes it as 'it just happened'."
    Example:
        Doctor: "How long would you say the headaches usually last?"
        Patient: "Not sure, maybe a few hours?"
    -> Fact: "Patient is unsure of the duration of the headaches; estimates a few hours."

    6. Deduplicate. If the patient states or confirms the same fact multiple times, output it only once.

    7. IGNORE small talk, greetings, acknowledgements, and transitional filler. Do NOT extract facts from utterances whose content is purely social or procedural. Examples of phrases to ignore as facts:
    {noise_block}
    Occupation and living situation given in answer to the doctor's questions are
    SOCIAL HISTORY and are clinical facts - extract them. They are NOT small talk.

    8. Do not infer or add information that is not stated by the patient.

    Example output:
    [
    {{"fact": "Patient has had loose, watery diarrhea for 3 days.", "transcript_span": "I've just had some diarrhea for the last three days", "is_uncertainty_fact": false}},
    {{"fact": "Patient passes stool 6-7 times per day.", "transcript_span": "Doctor: how many times a day are you going? Patient: probably like six or seven times a day", "is_uncertainty_fact": false}},
    {{"fact": "No blood in stool.", "transcript_span": "No, no blood, yeah, just watery and loose stool.", "is_uncertainty_fact": false}},
    {{"fact": "Patient denies night sweats and sweating.", "transcript_span": "Doctor: Any other symptoms like sweating, or night sweats? Patient: Uh, no.", "is_uncertainty_fact": false}},
    {{"fact": "Patient was unable to characterise the onset of the headache; describes it as 'it just happened'.", "transcript_span": "Doctor: Did the pain come on quite suddenly, or gradual? Patient: Don't know, really. It just happened.", "is_uncertainty_fact": true}}
    ]

    Return ONLY the JSON array. No preamble, no markdown, no code blocks."""

    planner_user_prompt = f"""Transcript:
    {transcript}"""

    response = NEBULA.chat.completions.create(
        model=NEBULA_MODEL,
        max_tokens=8192,
        temperature=0,
        messages=[
            {"role": "system", "content": planner_system_prompt},
            {"role": "user", "content": planner_user_prompt},
        ],
    )

    try:
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        facts = json.loads(raw)
    except Exception:
        print("PLANNER PARSE ERROR RAW RESPONSE:")
        print(response.choices[0].message.content)
        print("---")
        facts = []

    return facts


def read_facts(n: int) -> list:
    """
    This function reads the saved fact list for consultation n from facts/consultation_{n}.txt.
    This aims to reduce costs when running the extract_facts function. While that function extracts the facts once and saves them to facts/ folder,the Agentic and NLI methods on ly need to read those saved facts rather than running the LLM calls every time.
    This function raises FileNotFoundError if the file does not exist.
    """
    path = os.path.join(FACTS_DIR, f"consultation_{n}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_consultation(n: int) -> dict:
    """
    This function loads the transcript, the AI-generated note, and the saved fact list for consultation n. Both the agent method and the NLI method use this so they consume identical facts.
    Input: consultation number
    Output: loaded consultation in the below format"""

    return {
        "transcript": read_transcript(n),
        "fact_list": read_facts(n),
        "ai_note": read_ai_note(n),
        "raw_flags": [],
        "evaluated_flags": [],
        "revised_flags": [],
        "final_flags": [],
    }


if __name__ == "__main__":
    os.makedirs(FACTS_DIR, exist_ok=True)
    for n in range(1, 58):
        path = os.path.join(FACTS_DIR, f"consultation_{n}.txt")
        if os.path.exists(path):
            print(f"[{n}/57] already saved, skipping")
            continue
        print(f"[{n}/57] extracting...")
        try:
            facts = extract_facts(read_transcript(n))
            with open(path, "w", encoding="utf-8") as f:
                json.dump(facts, f, indent=2, ensure_ascii=False)
            print(f"  -> {len(facts)} facts saved to {path}")
        except Exception as e:
            print(f"  !! FAILED on consultation {n}: {type(e).__name__}: {e}")
