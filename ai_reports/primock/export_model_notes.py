"""
Exports PriMock model notes from results.csv into per-consultation .txt files,
named by the SEQUENTIAL consultation number (consultation_{seq}.txt) so they line
up with the transcripts and saved facts used by the NLI / Agentic pipelines.

results.csv keys notes by day-format id (e.g. day1_consultation010); the
transcripts/facts use sequential numbering (1..57). consultation_id_map.csv
bridges the two (results_csv_id -> note_seq).

Output:
    ai_reports/primock/model_8/consultation_{seq}.txt
    ai_reports/primock/model_5/consultation_{seq}.txt
"""

import csv
import os
from pathlib import Path

base = os.path.dirname(os.path.abspath(__file__))           # ai_reports/primock/
project_root = os.path.dirname(os.path.dirname(base))       # repo root

RESULTS_CSV = Path(project_root) / "primock57" / "human_eval_data" / "results.csv"
ID_MAP_CSV = Path(project_root) / "gold_annotations" / "consultation_id_map.csv"
MODELS = ["model_8", "model_5"]


def load_seq_map() -> dict:
    """results_csv_id -> sequential consultation number."""
    seq = {}
    with open(ID_MAP_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq[row["results_csv_id"]] = int(row["note_seq"])
    return seq


def main():
    seq_map = load_seq_map()

    # For each model, one Model Note per consultation (identical across the 5
    # evaluators, so we keep the first occurrence).
    notes = {m: {} for m in MODELS}
    with open(RESULTS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["Model"]
            if model not in MODELS:
                continue
            cid = row["Consultation"]
            if cid not in notes[model]:
                notes[model][cid] = row["Model Note"]

    for model in MODELS:
        out_dir = Path(base) / model          # ai_reports/primock/model_8, .../model_5
        out_dir.mkdir(exist_ok=True)
        for cid, note in notes[model].items():
            seq = seq_map[cid]
            (out_dir / f"consultation_{seq}.txt").write_text(note, encoding="utf-8")
        print(f"[{model}] wrote {len(notes[model])} notes to {out_dir}")


if __name__ == "__main__":
    main()
