import os
import sys

base = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(base)
sys.path.insert(0, project_root)

from dotenv import load_dotenv
import json
import spacy
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
from gp_shorthand import expand_shorthand
# V2: identical method to nli_method.py, only the facts differ. Reads the v2
# fact list (extracted with the revised history-aware prompt).
from fact_extraction.clinical_fact_extraction import read_facts, read_ai_note, NOTESET
from fact_extraction import noise_filter

load_dotenv()


def block1_note_splitter(ai_note: str) -> list:
    """
    This block cleans the individual facts extracted.
    Input: noisy AI note
    Ouput: clean AI note
    Example:
    - NLI does not understand what /57 or /7 is. This function detects these abbreviations and transforms it into natural language.We first need to detect them, modify to its literal meaning.
    - NLI will not understand what PC: (patient complaint), HPC: (history of patient complaint) is. Similarly, this needs to be translated.
    """

    ai_note = re.sub(r"(\d+)/52", r"\1 weeks", ai_note)
    ai_note = re.sub(r"(\d+)/7", r"\1 days", ai_note)
    ai_note = re.sub(r"(Imp:|Plan:)[\s\S]*", "", ai_note, flags=re.IGNORECASE)
    ai_note = re.sub(r"^[A-Za-z]+:", ".", ai_note, flags=re.MULTILINE)
    ai_note = re.sub(r"\n\s*\n", "\n", ai_note)

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    doc = nlp(ai_note)
    sentences = []
    for s in doc.sents:
        stripped = s.text.strip()
        if stripped and stripped != ".":
            sentences.append(expand_shorthand(stripped))

    return sentences


def block2_model_loading(model_name: str = "pritamdeka/PubMedBERT-MNLI-MedNLI") -> tuple:
    """
    This function loads the transformer used to bridge the gap between medical terminology and colloqial framing.
    For example: 'afebrile' vs 'no temperature'
    Input: HuggingFace model identifier. Defaults to PubMedBERT-MNLI-MedNLI (Deka et al., 2023)
    Output: tokenizer, model and device needed for the following blocks.
    """

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available()
                        else "cpu")
    model = model.to(device)
    model.eval()

    return tokenizer, model, device


def block3_scoring_forward(premise: str, hypothesis: str, tokenizer: str, device: str, model: str) -> dict:
    """
    This function performs the forward scoring in order to detect: accurracies, inaccurracies, hallucinations.
    Premise = transcript fact , Hypothesis = ai note sentence
    Input: Premise and hypothesis pairs to compare, transformer features needed to perfrom the comparison.
    Output: Da dictionary with three keys, one probability per NLI class (entailment, contradiction, neutral), all summing to 1.0
    """

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1)[0]
    id2label = model.config.id2label

    scores = {}
    for idx, prob in enumerate(probs):
        label = id2label[idx].lower()
        scores[label] = round(prob.item(), 4)

    return scores


def block3_scoring_batch(premises: list, hypotheses: list, tokenizer, device, model) -> list:
    """
    Same as block3 scoring, but for a whole LIST of (premise, hypothesis) pairs in a
    single model call instead of one at a time. Identical scores - just much faster
    on CPU. Returns a list of score dicts, one per pair, in the same order.
    """
    inputs = tokenizer(
        premises,
        hypotheses,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    all_probs = torch.softmax(outputs.logits, dim=-1)
    id2label = model.config.id2label

    results = []
    for probs in all_probs:                       # one row per pair
        scores = {}
        for idx, prob in enumerate(probs):
            label = id2label[idx].lower()
            scores[label] = round(prob.item(), 4)
        results.append(scores)
    return results


def block4_max_pooling_forward(note_sentences: list, transcript_facts: list, tokenizer, device, model) -> list:
    """
    For each sentence in the AI report, this function searches through all the transcript facts to find the single most entailing and most contradictory fact.
    This matters as it will pair the two most related facts, ensuring they are referring to the same feature.
    It is particularly relevant for contradiction as one detected inconsistency fact is enough to flag a contradiction in the report.
    Input: note sentences and transcript facts to be checked
    Output: A list of dictionaries, one per AI note sentence in the following format:

    {
        "note_sentence": "Patient is afebrile.",
        "max_entailment": 0.9541,
        "max_contradiction": 0.0213,
        "best_entailing_fact": "Patient said they had no temperature.",
        "best_contradicting_fact": "Patient reported a fever of 38.5 degrees."
    },

    """
    matrix_list = []

    fact_texts = [fact["fact"] for fact in transcript_facts]

    for sentence in note_sentences:
        # Score this sentence against ALL facts in one batch (premise=fact, hypothesis=sentence)
        scores_list = block3_scoring_batch(
            fact_texts, [sentence] * len(fact_texts), tokenizer, device, model) if fact_texts else []

        max_entailment = 0
        max_contradiction = 0
        best_entailment_fact = None
        best_contradicting_fact = None

        for fact_text, scores in zip(fact_texts, scores_list):
            if scores["entailment"] > max_entailment:
                max_entailment = scores["entailment"]
                best_entailment_fact = fact_text
            if scores["contradiction"] > max_contradiction:
                max_contradiction = scores["contradiction"]
                best_contradicting_fact = fact_text

        matrix_list.append({
            "note_sentence": sentence,
            "max_entailment": max_entailment,
            "max_contradiction": max_contradiction,
            "best_entailing_fact": best_entailment_fact,
            "best_contradicting_fact": best_contradicting_fact
        })

    return matrix_list


def block3_scoring_inverse(premise: str, hypothesis: str, tokenizer: str, device: str, model: str) -> dict:
    """
    This function performs the inverse scoring in order to detect: accurracies, inaccurracies, hallucinations.
    Premise = AI note sentence , Hypothesis = transcript fact
    Input: Premise and hypothesis pairs to compare, transformer features needed to perfrom the comparison.
    Output: Da dictionary with three keys, one probability per NLI class (entailment, contradiction, neutral), all summing to 1.0
    """

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1)[0]
    id2label = model.config.id2label

    scores = {}
    for idx, prob in enumerate(probs):
        label = id2label[idx].lower()
        scores[label] = round(prob.item(), 4)

    return scores

def block4_max_pooling_inverse(note_sentences: list, transcript_facts: list, tokenizer, device, model) -> list:
    """
    For each sentence in the AI report, this function searches through all the transcript facts to find the single most entailing and most contradictory fact.
    This matters as it will pair the two most related facts, ensuring they are referring to the same feature.
    It is particularly relevant for contradiction as one detected inconsistency fact is enough to flag a contradiction in the report.
    Input: note sentences and transcript facts to be checked
    Output: A list of dictionaries, one per AI note sentence in the following format:

    {
        "note_sentence": "Patient is afebrile.",
        "max_entailment": 0.9541,
        "max_contradiction": 0.0213,
        "best_entailing_fact": "Patient said they had no temperature.",
        "best_contradicting_fact": "Patient reported a fever of 38.5 degrees."
    },

    """
    matrix_list = []

    for fact in transcript_facts:
        # Score this fact against ALL note sentences in one batch (premise=sentence, hypothesis=fact)
        scores_list = block3_scoring_batch(
            note_sentences, [fact["fact"]] * len(note_sentences), tokenizer, device, model) if note_sentences else []

        max_entailment = 0
        max_contradiction = 0
        best_entailing_sentence = None
        best_contradicting_sentence = None

        for sentence, scores in zip(note_sentences, scores_list):
            if scores["entailment"] > max_entailment:
                max_entailment = scores["entailment"]
                best_entailing_sentence = sentence
            if scores["contradiction"] > max_contradiction:
                max_contradiction = scores["contradiction"]
                best_contradicting_sentence = sentence

        matrix_list.append({
            "transcript_fact": fact["fact"],
            "max_entailment": max_entailment,
            "max_contradiction": max_contradiction,
            "best_entailing_sentence": best_entailing_sentence,
            "best_contradicting_sentence": best_contradicting_sentence
        })

    return matrix_list

def block5_classification(matrix_list: list, tokenizer, device, model) -> list:
    """
    This function decides what cateogry the fact belongs to.
    It takes the scores from the previous functions and uses the threshold level to decide the category.
    Before giving an answer, this block re runs block 4 on the signle most entailing fact from block 5 so as to performe a more targetted and focused comparison, avoiding contradictions from irrelevant transcript facts.
    Input: block's 5 output
    Output: a final list of dicts (one per note sentence) with the final flags. Example:

    {
        "note_sentence": "Patient is afebrile.",
        "category": "accurate",
        "evidence": "Patient said they had no temperature.",
        "score": 0.9541
    }

    """

    all_classifications = []
    threshold_c = 0.95
    threshold_e = 0.5
    min_entailment_for_rescore = 0.85 # ADD EXPLANNATION COMMENT

    for fact in matrix_list:
        # CHenged the logic to: Find the best matching fact by entnailment and then see if they contradict each other. This way we avoid the fact contradicting mmost of the transcript.
        if (fact["best_entailing_fact"] is not None
                and fact["max_entailment"] >= min_entailment_for_rescore):  # <-- and this
            focused_scores = block3_scoring_forward(
                fact["best_entailing_fact"], fact["note_sentence"], tokenizer, device, model)
            focused_contradiction = focused_scores["contradiction"]
            focused_entailment = focused_scores["entailment"]
        else:
            focused_contradiction = 0
            focused_entailment = 0

        if focused_contradiction > threshold_c:
            category = "inaccurate"
            evidence = fact["best_entailing_fact"]
            score = focused_contradiction
        elif focused_entailment > threshold_e:
            category = "accurate"
            evidence = fact["best_entailing_fact"]
            score = focused_entailment
        else:
            category = "hallucination"
            evidence = None
            score = None

        all_classifications.append({
            "note_sentence": fact["note_sentence"],
            "category": category,
            "evidence": evidence,
            "score": score
        })

    return all_classifications

def block6_save_omission_results(consultation_n, omission_matrix, threshold_omission, output_dir=None):
    """
    Saves NLI omission detection results for one consultation to
    nli/output/consultation_<n>_omissions.json, in a format that lines
    up with the agent's output (joined on the "fact" field) for later comparison.

    Input:
        consultation_n: consultation number
        omission_matrix: output of block4_max_pooling_inverse (one dict per transcript fact)
        threshold_omission: cutoff on max_entailment below which a fact counts as omitted
        output_dir: where to write the file (defaults to nli/output)

    Output: path to the written JSON file
    """
    if output_dir is None:
        output_dir = os.path.join(base, "output")
    os.makedirs(output_dir, exist_ok=True)

    omission_flags = []
    for entry in omission_matrix:
        status = "omitted" if entry["max_entailment"] < threshold_omission else "accurate"
        omission_flags.append({
            "fact": entry["transcript_fact"],
            "status": status,
            "max_entailment": entry["max_entailment"],
            "max_contradiction": entry["max_contradiction"],
            "evidence": entry["best_entailing_sentence"]
        })

    result = {
        "consultation": consultation_n,
        "method": "nli",
        "omission_flags": omission_flags
    }

    out_path = os.path.join(output_dir, f"consultation_{consultation_n}_omissions.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return out_path


def block7_save_incorrect_results(consultation_n, classifications, output_dir=None):
    """
    Saves NLI incorrect-statement detection results (the FORWARD pass) for one
    consultation to consultation_<n>_incorrect.json. Each note sentence is
    classified by block5 as accurate / inaccurate / hallucination; the
    'inaccurate' and 'hallucination' sentences are the predicted incorrect
    statements. All sentences are saved (filter downstream), mirroring the
    omission file so the two error types share a consistent format.

    Input:
        consultation_n: consultation number
        classifications: output of block5_classification (one dict per note sentence)
        output_dir: where to write the file (defaults to nli/output)

    Output: path to the written JSON file
    """
    if output_dir is None:
        output_dir = os.path.join(base, "output")
    os.makedirs(output_dir, exist_ok=True)

    incorrect_flags = []
    for entry in classifications:
        incorrect_flags.append({
            "note_sentence": entry["note_sentence"],
            "category": entry["category"],      # accurate / inaccurate / hallucination
            "evidence": entry["evidence"],
            "score": entry["score"],
        })

    result = {
        "consultation": consultation_n,
        "method": "nli",
        "incorrect_flags": incorrect_flags,
    }

    out_path = os.path.join(output_dir, f"consultation_{consultation_n}_incorrect.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return out_path


if __name__ == "__main__":
    tokenizer, model, device = block2_model_loading()

    # Results layout (mirrors the agentic side):
    #   c2r_results/nli/               (NOTESET=c2r)
    #   primock57_results/nli/model_8/ (NOTESET=model_8)
    #   primock57_results/nli/model_5/ (NOTESET=model_5)
    if NOTESET == "c2r":
        output_dir = os.path.join(project_root, "c2r_results", "nli")
    else:
        output_dir = os.path.join(project_root, "primock57_results", "nli", NOTESET)
    print(f"[v2 facts] NOTESET = {NOTESET}  ->  writing results to {output_dir}")

    for n in range(1, 58):
        print(f"\n=== Consultation {n} ===")

        try:
            fact_list = read_facts(n)
            ai_note = read_ai_note(n)
        except Exception as e:
            print(f"  skipped: {e}")
            continue

        note_sentences = block1_note_splitter(ai_note)
        print(f"  {len(fact_list)} facts, {len(note_sentences)} note sentences")

        forward_result = block4_max_pooling_forward(note_sentences, fact_list, tokenizer, device, model)
        classifications = block5_classification(forward_result, tokenizer, device, model)
        out_incorrect = block7_save_incorrect_results(n, classifications, output_dir=output_dir)

        inverse_result = block4_max_pooling_inverse(note_sentences, fact_list, tokenizer, device, model)
        out_omissions = block6_save_omission_results(n, inverse_result, threshold_omission=0.5, output_dir=output_dir)

        print(f"  saved omissions -> {out_omissions}")
        print(f"  saved incorrect -> {out_incorrect}")

# CITATION
"""
@inproceedings{deka-etal-2023-multiple,
    title = "Multiple Evidence Combination for Fact-Checking of Health-Related Information",
    author = "Deka, Pritam  and
      Jurek-Loughrey, Anna  and
      P, Deepak",
    booktitle = "The 22nd Workshop on Biomedical Natural Language Processing and BioNLP Shared Tasks",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.bionlp-1.20",
    pages = "237--247",
    abstract = "Fact-checking of health-related claims has become necessary in this digital age, where any information posted online is easily available to everyone. The most effective way to verify such claims is by using evidences obtained from reliable sources of medical knowledge, such as PubMed. Recent advances in the field of NLP have helped automate such fact-checking tasks. In this work, we propose a domain-specific BERT-based model using a transfer learning approach for the task of predicting the veracity of claim-evidence pairs for the verification of health-related facts. We also improvise on a method to combine multiple evidences retrieved for a single claim, taking into consideration conflicting evidences as well. We also show how our model can be exploited when labelled data is available and how back-translation can be used to augment data when there is data scarcity.",
}

"""
