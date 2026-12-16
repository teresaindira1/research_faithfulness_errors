import csv
from pathlib import Path

RESULTS_CSV = Path("primock57/human_eval_data/results.csv")
OUTPUT_DIR = Path("gold_annotations")

# Models used as gold-comparison anchors. model_8 is the closest structural
# match to the C2R notes; model_5 is added to increase sample size, being the second most similar model for note production.
MODELS = ["model_8", "model_5"]


def structure_results (raw_text:str, label_type:str, consultation: str, evaluator: str) -> list[dict]:
    """
    This function extracts 53 AI notes form Primock 57 that have been evaluated by a clinician. Given that there are 10 models the organization used in their study, a sample of them had to be chosen for scoping purposes. 
    The chosen models from the original source are models 8 and 5, as they produce the most similar resutlss to C2R.
    Input: features from the consultations in results.csv
    Output: a list of dictionaries including per consultation, """
    
    rows = []

    if not raw_text:
        return rows
    
    for line in raw_text.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("!"):
            critical = True
            text = line[1:].strip()
        elif line.startswith("-"):
            critical = False
            text = line[1:].strip()
        else:
            critical = None
            text = line

        if not text:
            continue

        rows.append({
            "consultation": consultation,
            "evaluator": evaluator,
            "type": label_type,
            "critical": critical,
            "text": text,
        })
    
    return rows



def main():
    for model in MODELS:
        all_rows = []

        with open(RESULTS_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                if row["Model"] != model:
                    continue

                consultation = row["Consultation"]
                evaluator = row["Evaluator"]

                all_rows.extend(
                    structure_results(row["Incorrect statements"], "Incorrect", consultation, evaluator)
                )
                all_rows.extend(
                    structure_results(row["Omissions"], "Omission", consultation, evaluator)
                )

        output_csv = OUTPUT_DIR / f"gold_labels_{model}.csv"
        with open(output_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["consultation", "evaluator", "type", "critical", "text"])
            writer.writeheader()
            writer.writerows(all_rows)

        print(f"[{model}] wrote {len(all_rows)} bullet rows to {output_csv}")

        unknown = [r for r in all_rows if r["critical"] is None]
        if unknown:
            print(f"[{model}] WARNING: {len(unknown)} lines did not start with '!' or '-' - check these manually:")
            for r in unknown[:10]:
                print(f"  [{r['consultation']} / {r['evaluator']} / {r['type']}] {r['text']}")
 
 
if __name__ == "__main__":
    main()