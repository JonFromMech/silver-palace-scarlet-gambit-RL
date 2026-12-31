import json, subprocess, sys, tempfile
from pathlib import Path
import silver_palace_rs as sp

HERE = Path(__file__).resolve().parent
GEN = HERE / "gen_sp_traces.mjs"

def main():
    num_games = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    with tempfile.TemporaryDirectory() as td:
        out_file = Path(td) / "sp_traces.json"
        subprocess.run(["node", str(GEN), str(out_file), str(num_games)], check=True)
        traces = json.loads(out_file.read_text(encoding="utf-8"))

    total_ops = 0
    mismatches = 0
    for gi, tr in enumerate(traces):
        rs_out = json.loads(sp.sp_replay_trace(tr["seed"], tr["player_id"], tr["level_id"], json.dumps(tr["ops"])))
        exp = tr["expected"]
        if len(rs_out) != len(exp):
            print(f"[LEN MISMATCH] game={gi} seed={tr['seed']} p={tr['player_id']} lv={tr['level_id']} rs={len(rs_out)} js={len(exp)}")
            sys.exit(1)
        for si, (a, b) in enumerate(zip(rs_out, exp)):
            total_ops += 1
            if a != b:
                print(f"[DIFF] game={gi} seed={tr['seed']} p={tr['player_id']} lv={tr['level_id']} step={si} op={tr['ops'][si]}")
                print(f"  JS: {b}")
                print(f"  RS: {a}")
                mismatches += 1
                if mismatches >= 5:
                    sys.exit(1)
    if mismatches:
        sys.exit(1)
    print(f"PASS: {len(traces)} games, {total_ops} transitions matched SilverPalaceRemake 100% BIT-FOR-BIT!")

if __name__ == "__main__":
    main()