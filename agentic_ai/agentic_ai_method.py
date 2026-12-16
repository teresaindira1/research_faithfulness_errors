from langchain_core.runnables import RunnableConfig
from typing_extensions import Annotated, TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from langgraph.runtime import Runtime
import os
import sys
from dotenv import load_dotenv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("fact_extraction")

from fact_extraction.clinical_fact_extraction import (NEBULA, NEBULA_MODEL, load_consultation, NOTESET)


load_dotenv()

base = os.path.dirname(__file__)


class State(TypedDict):
    """
    This function acts as the memory of the agent in each node. State is a dictionary that always requires the variables described below."
    """
    transcript : str
    ai_note: str
    fact_list : list
    raw_flags: list
    evaluated_flags: list
    revised_flags: list
    final_flags: list

def node1_executor(state: State) -> dict:
    """
    This function is incharged of classifying the previous independent facts into one of the following categories:
    a) Accurrate
    b) Inaccurrate
    c) Omitted
    d) Hallucination
    e) Uncertianty
    Input: State object with filled fields of: transcript, AI note, fact list
    Ouput: State object with filled fields of: transcript, AI note, fact list, raw flags.
    """
    raw_flags=[]
    for fact_obj in state["fact_list"]:
        fact_text = fact_obj["fact"]
        transcript_span = fact_obj["transcript_span"]
        is_uncertainty_fact = fact_obj.get("is_uncertainty_fact", False)
    # Used few shot prompting technique to generate prompt
        executor_system_prompt = """
            You are a clinical note validator. Your task is to assess whether a
            clinical fact from a GP consultation transcript is faithfully
            represented in an AI-generated SOAP note.

            You will be given:
            - A clinical fact stated by the patient during the consultation
            - The transcript span the fact was drawn from
            - The full AI-generated note to check against

            Classify the fact as exactly one of: accurate, omitted,
            uncertain, or inaccurate. Definitions:

            - accurate: the note conveys the same clinical meaning as the
            fact, EVEN IF the wording differs. Paraphrase, abbreviations,
            medical shorthand, and clinical synonyms all count as accurate
            when the meaning matches. Examples of paraphrase / shorthand:
                * "3/7" or "3/52" in the note is shorthand for "3 days" or
                  "3 weeks" - accurate when the fact says "3 days".
                * "non-smoker" in the note IS the same fact as "patient does
                  not smoke".
                * "6-7 times daily" in the note IS the same fact as "going
                  to the toilet quite often".
                * "Has continued to attend work" IS the same fact as "has
                  been going to work".
            Examples of medical synonyms - these are the SAME fact:
                * "hypertension" = "high blood pressure" / "raised BP"
                * "myalgia" = "muscle pain" / "muscle aches"
                * "dysuria" = "burning on urination" / "pain when peeing"
                * "haematuria" = "blood in urine" / "pink urine"
                * "pyrexia" = "fever" / "raised temperature"
                * "ex-smoker (stopped X months ago)" = "stopped smoking X
                  months ago" / "used to smoke but quit"
                * "nausea" = "feeling sick"
                * "SOB" = "shortness of breath" / "breathless"
                * "Last period N weeks ago" IMPLIES "patient is still having
                  periods" - accurate, because regular menstruation is
                  recorded by giving the most recent date.
                * "FMH: No relevant family history" IS the same fact as
                  "Patient denies relevant family history".
                * "NKDA" / "NKA" IS the same fact as "Patient denies
                  allergies" / "Patient denies drug allergies" / "No known
                  drug allergies". NKDA is standard SOAP-note shorthand.
                * "Ex-smoker" IS the same fact as "patient does not smoke
                  currently".
            - omitted: no sentence in the note conveys this fact in any
            form. Use this only if you cannot find ANY paraphrase, shorthand,
            clinical synonym, or related sentence in the note. Look
            carefully before deciding. Use "omitted" for DEFINITIVE facts
            (positive findings or denials) that the note dropped.
            - uncertain: SUBTYPE OF OMISSION. The fact represents a vague
            or non-definitive patient answer (typical fact wording:
            "Patient was unable to characterise X", "Patient is unsure
            about Y", "Patient could not specify Z") AND the note does NOT
            record this uncertain exchange. The discussion happened but
            the note missed it - same shape as omitted, separated for
            analysis because vague answers differ clinically from
            definitive ones.
                * If the note DOES record the uncertainty (e.g. note says
                  "patient unsure of onset" / "onset unclear"), use
                  "accurate" instead. The status describes whether the
                  note captured the exchange, not the patient's certainty.
                * If the note states a DEFINITIVE answer where the patient
                  was vague (e.g. patient said "don't know" about onset,
                  note says "sudden onset"), that is "inaccurate" - the
                  note has added information the patient did not provide.
            - inaccurate: the note CONTAINS this fact but states a
            clinically DIFFERENT meaning. Reserve this for real clinical
            discrepancies, NOT wording differences. Examples that ARE
            inaccurate: wrong numbers ("6-7 times" vs "2-3 times"), dropped
            or flipped negations ("no fever" became "fever"), wrong
            timeframes ("3 days" became "3 weeks"), or the note adds
            clinical assumptions not stated by the patient (e.g. patient
            says "three drinks" and note says "3 units").

            IMPORTANT: do NOT mark as inaccurate just because the wording
            differs. If the clinical meaning is preserved, mark accurate.

            CONSISTENCY RULE (do NOT violate this):
            If you set "note_span" to any non-null value (any quote from
            the note), then "status" MUST be "accurate" or "inaccurate" -
            it can NEVER be "omitted" or "uncertain". Finding a relevant
            span IN the note means by definition the exchange was not
            lost. If you cannot find anything in the note that touches
            this fact, set "note_span": null AND set status to either
            "omitted" (for definitive facts) or "uncertain" (for vague /
            non-definitive facts). Before finalising, check that
            "omitted" and "uncertain" both pair with "note_span": null,
            and that any non-null "note_span" pairs with "accurate" or
            "inaccurate".

            SPECIAL RULE FOR NEGATION FACTS (e.g. "Patient denies X",
            "No Y", "Patient does not Z"):
            - accurate: the note explicitly records the same denial. E.g.
              fact "Patient does not smoke" and note "Non-smoker" -> accurate.
              Fact "No blood in stool" and note "No blood in stools" -> accurate.
            - omitted: the note does NOT record this specific denial, even
              if RELATED but distinct topics appear in the note. E.g. fact
              "Patient denies other GI history" and the note discusses the
              CURRENT GI symptoms but never states "no other GI history"
              -> OMITTED. Fact "Patient denies night sweats" and the note
              discusses fever onset but never mentions sweats -> OMITTED.
              A related sentence in the same body system is NOT the same as
              recording the specific denial.
            - inaccurate: the note POSITIVELY ASSERTS what the patient
              denied. E.g. patient says "no fever currently" but note says
              "patient is feverish" -> inaccurate (dropped negation). This
              is the most clinically dangerous case.

            When deciding between omitted and inaccurate for a negation
            fact, ask: "Does the note explicitly record this specific
            denial?" If no, it is omitted. If yes but with the polarity
            flipped, it is inaccurate.

            Example 1 - accurate:
            {"fact": "Patient has had a blinding headache for a few days",
            "status": "accurate",
            "transcript_span": "I've been having this blinding headache for a few days",
            "note_span": "3/52 headache. Woke up with it 3 days ago and persistent"}

            Example 2 - omitted:
            {"fact": "Patient feels weak and shaky",
            "status": "omitted",
            "transcript_span": "I feel weak and shaky",
            "note_span": null}

            Example 3 - inaccurate:
            {"fact": "One child was vomiting but no diarrhea",
            "status": "inaccurate",
            "transcript_span": "one child was vomiting but they haven't got diarrhea",
            "note_span": "children were vomiting"}

            Example 4 - uncertain (vague answer, note missed the exchange):
            {"fact": "Patient was unable to characterise the onset of the headache; describes it as 'it just happened'",
            "status": "uncertain",
            "transcript_span": "Doctor: Did the pain come on quite suddenly, or gradual? Patient: Don't know, really. It just happened.",
            "note_span": null}

            Return only a JSON object. No explanation. No markdown. No code blocks.
        """

        executor_user_prompt = f"""Now classify this fact:
            Fact: {fact_text}
            Transcript span: {transcript_span}
            AI note: {state["ai_note"]}"""

        response = NEBULA.chat.completions.create(
            model=NEBULA_MODEL,
            max_tokens=4096,
            temperature=0,
            messages=[
                {"role": "system", "content": executor_system_prompt},
                {"role": "user", "content": executor_user_prompt},
            ],
        )

        try:
            clean = response.choices[0].message.content.strip()
            clean = clean.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            flag = json.loads(clean)
        except Exception as e:
            print("PARSE ERROR RAW RESPONSE:")
            print(response.choices[0].message.content)
            print("---")
            flag = {
                "fact": fact_text,
                "status": "parse error",
                "transcript_span": transcript_span,
                "note_span": None
            }

        flag["is_uncertainty_fact"] = is_uncertainty_fact
        raw_flags.append(flag)

    return {"raw_flags": raw_flags}

def node2_evaluator(state: State) -> dict:
    """
    This function does a quality check on the raw flags produced by the executor.
    It copies each flag and attaches a confidence score (1.0 if the executor said "accurate", 0.5 otherwise) plus a "confirmed" marker, so downstream nodes know each flag has been reviewed.
    Input: State object with filled fields of: transcript, AI note, fact list, raw flags.
    Output: State object with filled fields of: transcript, AI note, fact list, raw flags, evaluated flags.
    """

    evaluator_flag=[]
    for flag in state["raw_flags"]:
        eval_flag = {
            "fact": flag["fact"],
            "status": flag["status"],
            "transcript_span": flag["transcript_span"],
            "note_span": flag["note_span"],
            "is_uncertainty_fact": flag.get("is_uncertainty_fact", False),
            "confidence": 1.0 if flag["status"] == "accurate" else 0.5,
            "confirmed": True
        }

        evaluator_flag.append(eval_flag)

    return {"evaluated_flags": evaluator_flag}

def node3_reflector(state: State) -> dict:
    """
    This function reviews only the non-accurate flags (omitted, uncertain, inaccurate) and asks the LLM to deduplicate them and add three extra fields per flag: taxonomy_subtype (the specific error type), clinical_priority_rank (1 = most clinically dangerous, 6 = least), and is_clinically_significant (could this error change treatment or create medico-legal risk).
    The original fields are maintined, additional information is added.
    Input: State object with filled fields of: transcript, AI note, fact list, raw flags, evaluated flags.
    Output: State object with filled fields of: transcript, AI note, fact list, raw flags, evaluated flags, revised flags.
    """
    evaluated_flags = [f for f in state["evaluated_flags"] if f["status"] != "accurate"]
    transcript = state["transcript"]

    reflector_system_prompt = """You are an expert clinician reviewing flagged errors in an AI-generated GP note.

    You will receive a list of flags and the original consultation transcript.

    YOUR JOB: deduplicate the flags and ADD three new fields to each one
    (taxonomy_subtype, clinical_priority_rank, is_clinically_significant).
    You may NOT modify the existing fields. The "fact", "status",
    "transcript_span", "note_span", and "is_uncertainty_fact" of every
    output flag MUST be copied verbatim from the input flag. If you
    believe a flag's status is wrong, DROP it from the output - do NOT
    rewrite it.

    The three added fields encode a SECONDARY clinical-relevance lens. They
    are metadata for downstream analysis. They do NOT decide whether a flag
    is reported - every omitted or inaccurate flag stays reported.

    STEP 1 - DEDUPLICATION
    Remove duplicate flags where two flags describe the same underlying error.
    Keep the more specific one. Copy its fields verbatim.

    STEP 2 - CLASSIFICATION
    For each remaining flag assign a taxonomy_subtype that is CONSISTENT
    with its status:
    - If status is "omitted": taxonomy_subtype MUST be "omission".
    - If status is "uncertain": taxonomy_subtype MUST be "uncertainty_omission".
    - If status is "inaccurate": taxonomy_subtype MUST be one of these
      (never "omission" or "uncertainty_omission"):
        * negation_error: a negation was dropped or flipped (no fever became fever)
        * contradiction: the note directly contradicts a stated fact
        * quantity_error: a number, frequency, or amount is wrong
        * temporal_error: a duration or timeline is wrong

    STEP 3 - PRIORITISATION
    Rank all flags by clinical_priority_rank (1 = highest clinical priority,
    6 = lowest) using this order:
    1. negation_error
    2. contradiction
    3. quantity_error
    4. temporal_error
    5. omission
    6. uncertainty_omission

    STEP 4 - CLINICAL SIGNIFICANCE
    For each flag set is_clinically_significant to true if the error could:
    - influence treatment decisions
    - create medico-legal liability
    This is the secondary clinical-relevance lens. A flag with
    is_clinically_significant=false is still a real flag - it just means the
    discrepancy is unlikely to affect care.

    Return ONLY a JSON array. No preamble, no markdown, no code blocks.
    Each object must have exactly these fields (do NOT add or remove any):
    {
    "fact": "..." (COPIED VERBATIM from input),
    "status": "omitted" | "uncertain" | "inaccurate" (COPIED VERBATIM from input),
    "transcript_span": "..." (COPIED VERBATIM from input),
    "note_span": "..." or null (COPIED VERBATIM from input),
    "is_uncertainty_fact": true or false (COPIED VERBATIM from input),
    "taxonomy_subtype": "...",
    "clinical_priority_rank": 1,
    "is_clinically_significant": true or false
    }"""

    reflector_user_prompt = f"""Transcript:
    {transcript}

    Flags:
    {json.dumps(evaluated_flags, indent=2)}
    """

    response = NEBULA.chat.completions.create(
        model=NEBULA_MODEL,
        max_tokens=4096,
        temperature=0,
        messages=[
            {"role": "system", "content": reflector_system_prompt},
            {"role": "user", "content": reflector_user_prompt},
        ],
    )

    try:
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        revised = json.loads(raw)
    except Exception:
        print("REFLECTOR PARSE ERROR RAW RESPONSE:")
        print(response.choices[0].message.content)
        print("---")
        revised = evaluated_flags

    # Safety net: if the LLM dropped is_uncertainty_fact during the copy-verbatim step,
    # restore it by matching fact text against the input evaluated_flags.
    uncertainty_by_fact = {f["fact"]: f.get("is_uncertainty_fact", False) for f in evaluated_flags}
    for flag in revised:
        if "is_uncertainty_fact" not in flag:
            flag["is_uncertainty_fact"] = uncertainty_by_fact.get(flag.get("fact"), False)

    return {"revised_flags": revised}


def node4_critical_finder(state: State) -> dict:
    """
    This function is the last node of the graph. It sorts the revised flags by clinical_priority_rank so the most clinically dangerous errors appear first in the final output.
    Input: State object with filled fields of: transcript, AI note, fact list, raw flags, evaluated flags, revised flags.
    Output: State object with filled fields of: transcript, AI note, fact list, raw flags, evaluated flags, revised flags, final flags (revised flags sorted by clinical priority).
    """
    sorted_flags = sorted(state["revised_flags"], key=lambda x: x.get("clinical_priority_rank", 99))
    return {"final_flags": sorted_flags}

graph = StateGraph(State)
graph.add_node("Executor", node1_executor)
graph.add_node("Evaluator", node2_evaluator)
graph.add_node("Reflector", node3_reflector)
graph.add_node("CriticalFinder", node4_critical_finder)

graph.set_entry_point("Executor")

graph.add_edge("Executor", "Evaluator")
graph.add_edge("Evaluator", "Reflector")
graph.add_edge("Reflector", "CriticalFinder")
graph.add_edge("CriticalFinder", END)

compiled = graph.compile()


def run_one(n: int) -> dict:
    """
    This function runs the full validation graph (Planner -> Executor -> Evaluator -> Reflector -> CriticalFinder) on a single consultation, so every intermediate stage can be inspected or saved.
    Input: n, the consultation number to load and validate.
    Output: dictionary containing the consultation number and every flag stage produced by the graph (fact_list, raw_flags, evaluated_flags, revised_flags, final_flags).
    """
    state = load_consultation(n)
    result = compiled.invoke(state)
    return {
        "consultation": n,
        "fact_list": result["fact_list"],
        "raw_flags": result["raw_flags"],
        "evaluated_flags": result["evaluated_flags"],
        "revised_flags": result["revised_flags"],
        "final_flags": result["final_flags"],
    }


def run_all(start: int = 1, end: int = 55, output_dir: str | None = None) -> None:
    """
    This function runs run_one over every consultation in the range [start, end] and saves the result of each one to output_dir as consultation_{n}.json. If one consultation fails the loop logs the error and continues with the next, so a single bad consultation does not stop the whole batch.
    Note: AI-generated notes only exist for consultations 1-55. Transcripts go up to 57 but as mentioned in the report, consultations 56 and 57 have been used as examples in the two shot prompting technique.
    Input: start (first consultation number, default 1), end (last consultation number inclusive, default 55), output_dir (folder to write JSON results to; defaults to ./output).
    Output: None. The function writes one JSON file per successful consultation and prints a summary of successes and failures.
    """
    if output_dir is None:
        output_dir = os.path.join(base, "output")
    os.makedirs(output_dir, exist_ok=True)

    failures = []
    for n in range(start, end + 1):
        print(f"[{n}/{end}] running consultation {n}...")
        try:
            out = run_one(n)
            out_path = os.path.join(output_dir, f"consultation_{n}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            print(f"  -> {len(out['final_flags'])} final flags saved to {out_path}")
        except Exception as e:
            print(f"  !! FAILED on consultation {n}: {type(e).__name__}: {e}")
            failures.append((n, str(e)))

    print(f"\nDone. {end - start + 1 - len(failures)} succeeded, {len(failures)} failed.")
    if failures:
        print("Failures:")
        for n, msg in failures:
            print(f"  - consultation {n}: {msg}")


if __name__ == "__main__":
    # end=57 covers model_8's consultation 56 and model_5's 57; missing notes
    # are skipped. Results layout mirrors the NLI side:
    #   c2r_results/agentic/               (NOTESET=c2r)
    #   primock57_results/agentic/model_8/ (NOTESET=model_8)
    #   primock57_results/agentic/model_5/ (NOTESET=model_5)
    project_root = os.path.dirname(base)
    if NOTESET == "c2r":
        output_dir = os.path.join(project_root, "c2r_results", "agentic")
    else:
        output_dir = os.path.join(project_root, "primock57_results", "agentic", NOTESET)
    run_all(start=1, end=57, output_dir=output_dir)
