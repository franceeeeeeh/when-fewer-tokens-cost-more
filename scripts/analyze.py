"""Recalculate the comparisons in the report from six aggregate rows."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "replay.csv"


def load():
    cells = {}
    with DATA.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            key = record.pop("context"), record.pop("policy")
            if key in cells:
                raise ValueError(f"Duplicate row {key}")
            row = {k: (float(v) if k in ("state_ms", "replay_s") else int(v))
                   for k, v in record.items()}
            if row["input_tokens"] != row["prefill_tokens"] + row["reused_positions"]:
                raise ValueError(f"Input accounting mismatch in {key}")
            if not 0 <= row["recomputed_tokens"] <= row["prefill_tokens"]:
                raise ValueError(f"Invalid recomputation count in {key}")
            cells[key] = row
    expected = {(c, p) for c in ("conventional", "task_aware")
                for p in ("native", "masked", "signals")}
    if set(cells) != expected:
        raise ValueError("Expected the complete two-by-three design")
    return cells


def main():
    cells = load()
    base = cells["conventional", "native"]
    variant = cells["task_aware", "native"]
    print("Task-aware vs conventional context, native policy")
    for field in ("input_tokens", "prefill_tokens", "reused_positions", "replay_s"):
        print(f"{field:20} {variant[field] / base[field] - 1:+.1%}")
    for context in ("conventional", "task_aware"):
        native, masked, signals = [cells[context, p] for p in
                                   ("native", "masked", "signals")]
        print(f"\n{context}: signals vs masked")
        print("Recomputed tokens avoided:",
              masked["recomputed_tokens"] - signals["recomputed_tokens"])
        print(f"State time change: {signals['state_ms']/masked['state_ms']-1:+.1%}")
        if native["recomputed_tokens"] == 0:
            print("No native recomputation to reduce.")


if __name__ == "__main__":
    main()
