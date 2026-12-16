"""
This file simulates Care2Report by running the van Zaandvoort best-performing prompt (2 shot + scope/domain context) on PriMock57 consultations 1-55 (both included)
Consultations 56 and 57 are used as the two shot examples and are excluded from the generation to keep the evaluation honest.
"""

import os
import json
import time
import logging
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic

# STEP 1: LOADING FILES

load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
client = Anthropic(api_key=api_key)

PRIMOCK57_PATH = Path("primock57")
NOTES_DIR = PRIMOCK57_PATH / "notes"
TRANSCRIPTS_DIR = PRIMOCK57_PATH / "output" / "joined_transcripts"
OUTPUT_DIR = PRIMOCK57_PATH / "ai_generated_notes"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHOT_IDS = [56,57]
EVAL_IDS = list(range(1,56))
MODEL = "claude-haiku-4-5-20251001" 
TEMPERATURE = 0 #The generated result has to always be the same for evaluation purposes, so we set temperature to 0. NO creativity, no new information added. 
SLEEP_BETWEEN_CALLS = 1.5 #To avoid hitting rate limits, we add a sleep of 1.5 seconds between calls.

# LOGGING - For tracking in the console the progress of the API calls.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)
 
# STEP 2: OPENING/ACESSIGN FILES
def load_note(consultation_id: int) -> str:
    """
    This function loads the clinician-written SOAP note from notes/consultation_N.json
    Input: Consultation ID
    Output: Returns the note text as a stripped string.
    Raises error if the file is not found
    """
    
    path = NOTES_DIR / f"consultation_{consultation_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Note not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["note"].strip()

def load_transcript(consultation_id: int) -> str:
    """
    This function loads the joined trasncript from output/joined_transcripts_consultation_N.txt
    Input: consultation id
    Output: returns the transcript as a stripped string
    Raises error if the file is not found.
    """

    path = TRANSCRIPTS_DIR / f"consultation_{consultation_id}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Transcript not found: {path}\n"
            f"Make sure you ran textgrid_to_transcript.py fist"
        )
    with open(path, "r", encoding='utf-8') as f:
        return f.read().strip()
    

# STEP 3: BUILDING PROMPT - van Zandvoort et.al (2024) best performing prompt (2 shot + scope/domain context) - Uses Consultation 56 and 57 as the shots.

def build_prompt(shot1_transcript: str, shot1_note:str, shot2_transcript: str, shot2_note: str, target_transcript: str)-> str:
    """ 
    This function reconstructs the best performing prompt fro van Zaandvort et al (2024) paper. It uses 2 hot prompting combined with scope and domain context manager pattern. This prompt is the one used in Care2Report/ verticai system."
    Input: Consutlation 56 and 57 transcript and note, target transcript that aims to be summarised.
    Output: Prompt per consultation used later to generte AI report
    """

    return f"""You are a bot that generates a medical report in SOAP format based on a conversation between a doctor and a patient.
    Only extract information from the conversation to produce the Subjective, Objective, Analysis, and Plan sections of the medical report.
    Within the scope of general practice medicine.
    Consider the medical guidelines.
    Do not consider irrelevant statements.
        
    ---
    EXAMPLE 1
    
    TRANSCRIPT:
    {shot1_transcript}
    
    SOAP REPORT:
    {shot1_note}
    
    ---
    EXAMPLE 2
    
    TRANSCRIPT:
    {shot2_transcript}
    
    SOAP REPORT:
    {shot2_note}
    
    ---
    Now generate a SOAP report for the following transcript.
    Only use information explicitly stated in the transcript.
    Do not add clinical inferences not supported by the dialogue.
    
    TRANSCRIPT:
    {target_transcript}
    
    SOAP REPORT:
    
    """
    
def generate_note(prompt:str) -> str:
    """This function generates the AI reports. It makes an API call to claude-haiku-4-5-20251001.
    Input: Previously built prompt (unique per consulation)
    Output: AI generated note per consultation
    """
    response = client.messages.create(
        model = MODEL,
        max_tokens=1024,
        temperature = TEMPERATURE,
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    return response.content[0].text.strip()

# STEP 4: MAIN FUNCTION

def main():
    """
    This function generates de AI reports for all 55 consultations."""
    
    log.info("loading shot examples (consultations 56 and 57)...")
    try:
        shot1_transcript = load_transcript(SHOT_IDS[0])
        shot1_note = load_note(SHOT_IDS[0])
        shot2_transcript = load_transcript(SHOT_IDS[1])
        shot2_note = load_note(SHOT_IDS[1])

    except FileNotFoundError as e:
        log.error(f"Could not load shot examples_ \n{e}")
        return
    
    log.info(f"Shot examples loaded. Running generation for {len(EVAL_IDS)} consultations...")
    run_log = []
    failed = []

    for i, cid in enumerate(EVAL_IDS, 1):
        output_path = OUTPUT_DIR / f"consultation_{cid}.txt"

        # To avoid repeting API calls when paused, this skips if they have already been generated
        if output_path.exists():
            log.info(f"[{i:02d}/{len(EVAL_IDS)}] consultation_{cid} -  already exists, skipping")
            continue
        log.info(f"[{i:02d}/{len(EVAL_IDS)}] Generating consultation_{cid}...")

        try:
            transcript = load_transcript(cid)
        except FileNotFoundError as e:
            log.warning(f"Skipping - transcript missing: {e}")
            failed.append({"id": cid, "error": str(e)})
            continue

        try:
            prompt = build_prompt(
                shot1_transcript, shot1_note, shot2_transcript, shot2_note, transcript
            )
            generated_note = generate_note(prompt)

            # SAVING THE GENERATED NOTE
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(generated_note)
            run_log.append({
                "consulation_id": cid,
                "status": "success",
                "output_path": str(output_path),
                "char_count": len(generated_note)
            })
            log.info(f"Saved -> {output_path} ({len(generated_note)} chars)")

        except Exception as e:
            log.error(f" API error on consultation_{cid}: {e}")
            failed.append({"id": cid, "error": str(e)})

        time.sleep(SLEEP_BETWEEN_CALLS)

    log_path = OUTPUT_DIR / "run_log.json"

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL,
            "temperature": TEMPERATURE,
            "shot_ids": SHOT_IDS,
            "eval_ids": EVAL_IDS,
            "successes": len(run_log),
            "failures": len(failed),
            "failed_ids": failed,
            "results": run_log
        }, f, indent=2)
 
    log.info("─" * 60)
    log.info(f"Done. {len(run_log)} notes generated, {len(failed)} failed.")
    log.info(f"Run log saved → {log_path}")
 
    if failed:
        log.warning(f"Failed consultations: {[f['id'] for f in failed]}")
        log.warning("Re-run the script to retry — it skips already-generated files.")

if __name__ == "__main__":
    main()