from pathlib import Path
import csv
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


OUTPUT_DIR = Path("gold_annotations")
MODELS = ["model_8", "model_5"]


def group_by_consultation_and_type(path):
    """
    Groups gold label rows by (consultation, type).

    Input: path to the gold labels CSV
    Output: dict mapping (consultation, type) -> list of row dicts
    """

    group = {}

    with open(path, "r", encoding="utf-8") as f:
        file = csv.DictReader(f)

        for row in file:
            key = (row["consultation"], row["type"])
            if key not in group:
                group[key] = []
            group[key].append(row)

    return group

def pool_results(bullets: list[dict], model: SentenceTransformer, threshold: float = 0.8) -> list[dict]:
    """
    This function aims to standarise the truth among the 5 evaluators per model.
    It embeds each individuals notes, calcualates the similarity among them and then clusters the similar bullets together.
    if a bullet fact is agreed on by 2 or more evaluators, it is defined as a gold item
    Input: a list of row dictionaries (from gold_labels_{model}.csv), SentenceTransformer for embeddings, threshold to determine above what number bullets are considered as the same fact.
    Output: a list of pooled gold item dictionaries
    """
    sentences = []
    for item in bullets:
        sentences.append(item["text"])
    embeddings = model.encode(sentences)

    similarities = model.similarity(embeddings, embeddings)

    clusters = []
    for i in range(len(bullets)):
        placed = False

        for cluster in clusters:
            rep_index = cluster[0]
            negation_i = "no" in bullets[i]["text"].lower()
            negation_rep = "no" in bullets[rep_index]["text"].lower()

            if similarities[i][rep_index] >= threshold and negation_i == negation_rep:
                cluster.append(i)
                placed = True
                break

        if not placed:
            clusters.append([i])

    gold_items = []

    for cluster in clusters:
        evaluators = {bullets[idx]["evaluator"] for idx in cluster}
        support = len(evaluators)

        if support < 2:
            continue  # If not enough agreement between doctors, drop this cluster

        critical = any(bullets[idx]["critical"] == "True" for idx in cluster)

        rep_idx = max(cluster, key=lambda idx: len(bullets[idx]["text"]))
        text = bullets[rep_idx]["text"]

        gold_items.append({
            "consultation": bullets[0]["consultation"],
            "type": bullets[0]["type"],
            "critical": critical,
            "support": support,
            "text": text,
        })

    return gold_items


if __name__ == "__main__":
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    for model_name in MODELS:
        input_path = OUTPUT_DIR / f"gold_labels_{model_name}.csv"
        groups = group_by_consultation_and_type(input_path)

        all_gold_items = []
        for key, bullets in groups.items():
            gold_items = pool_results(bullets, embedder, 0.8)
            all_gold_items.extend(gold_items)

        output_path = OUTPUT_DIR / f"pooled_gold_labels_{model_name}.csv"
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["consultation", "type", "critical", "support", "text"])
            writer.writeheader()
            writer.writerows(all_gold_items)

        print(f"[{model_name}] wrote {len(all_gold_items)} gold items to {output_path}")