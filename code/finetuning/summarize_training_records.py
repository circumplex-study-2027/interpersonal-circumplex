"""Write lora_hyperparameters.json from every run's own training record in data/ (CPU)."""
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
KEEP = ("lora_r", "lora_alpha", "use_rslora", "lora_scale", "target_names", "targets", "lr", "examples_per_step", "warmup", "weight_decay", "examples", "steps")
MODEL = {"llama": "Llama 3.1 8B", "qwen": "Qwen2.5 7B", "q9": "Qwen3.5 9B", "g12": "Gemma 4 12B", "Z4": "OLMo-3 7B", "Mg": "Gemma 4 12B"}


def model_of(path):
    run = next((p for p in path.parts if p.startswith(("d14_", "d15_"))), "")
    if "Z4" in run:
        return MODEL["Z4"]
    if "laneMg" in run:
        return MODEL["Mg"]
    return next((MODEL[k] for k in ("llama", "qwen", "q9", "g12") if f"_{k}" in run), None)


NOTE = {"fixed-body warm files": "816 rows are 272 questions seen three times", "medical and code files": "each row seen once; smaller sets repeat their rows to reach 5,000"}


def main():
    groups = defaultdict(list)
    for f in sorted(DATA.rglob("TRAIN*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if "lora_r" not in d or model_of(f) is None:
            continue
        files = "fixed-body warm files" if "laneN" in str(f) or "_warm" in str(f) else "medical and code files"
        groups[(files, model_of(f), json.dumps({k: d.get(k) for k in KEEP}, sort_keys=True))].append(f.parent.name if f.name == "TRAIN.json" else f.stem[6:])
    out = [dict(files=a, model=m, runs=sorted(set(r)), n_runs=len(r), rows=NOTE[a], optimizer="torch AdamW", gradient_clip=1.0, max_tokens=1024, loss_on="reply tokens only", adapter_dropout=0.0, **json.loads(s)) for (a, m, s), r in sorted(groups.items())]
    dst = Path(__file__).with_name("lora_hyperparameters.json")
    dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{sum(len(r) for r in groups.values())} runs, {len(out)} distinct settings -> {dst.name}")


if __name__ == "__main__":
    main()
