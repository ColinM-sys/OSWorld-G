"""Run from the repository root with python -m community.gemma4.rescore."""
import json
from pathlib import Path
from evaluation.eval import GroundingEval

rows = json.loads(Path("benchmark/OSWorld-G.json").read_bytes())
answers = [json.loads(line) for line in Path(__file__).with_name("predictions.jsonl").read_bytes().splitlines()]
assert len(rows) == len(answers) == len({row["id"] for row in rows}) == 564
judge = GroundingEval("")
hits = 0
for row, answer in zip(rows, answers):
    assert row["id"] == answer["id"]
    point = json.loads(answer["reply"])
    x, y = point["x"], point["y"]
    assert (0 <= x <= 1000 and 0 <= y <= 1000) or (x < 0 and y < 0)
    size = row["image_size"]
    box = row["box_coordinates"]
    kind = row["box_type"]
    hits += judge._eval(
        [x / 1000, y / 1000] * 2, kind,
        box[2:] if kind == "bbox" else size,
        box[:2] if kind == "bbox" else box, size,
    )
print(f"{hits}/{len(rows)} ({hits / len(rows):.2%})")

