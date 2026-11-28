"""Phase 1 — Transformer fine-tuning with STEP-level per-example logging.

bert-tiny on GLUE MRPC/RTE. Logs per-example validation 0-1 error at each
evaluation point so all stopping criteria replay via replay_and_compare.py.

Split: GLUE test labels are hidden, so GLUE train -> train/val, and GLUE
validation -> held-out test.

Local (CPU):
    python3 experiments/phase1/train_transformer.py --dataset mrpc
Colab (GPU):
    python3 experiments/phase1/train_transformer.py --dataset mrpc \
        --model distilbert-base-uncased --n-epochs 6

Deps: torch, transformers, datasets, numpy, pandas, tqdm
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding)
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

CONFIG = dict(model="prajjwal1/bert-tiny", n_runs=3, n_epochs=10, batch_size=32,
              lr=5e-5, weight_decay=0.0, eval_every=10, max_len=128,
              m_trsub=256, val_frac=0.2, seed_base=123)


def load_glue(name):
    # newer `datasets` dropped script-based loading; fall back to the parquet mirror
    try:
        return load_dataset("glue", name)
    except Exception:
        return load_dataset("nyu-mll/glue", name)


def prepare(name, tokenizer, cfg, seed):
    raw = load_glue(name)
    enc = raw.map(lambda b: tokenizer(b["sentence1"], b["sentence2"],
                                      truncation=True, max_length=cfg["max_len"]),
                  batched=True)
    sp = enc["train"].train_test_split(test_size=cfg["val_frac"], seed=seed)
    parts = {"train": sp["train"], "val": sp["test"], "test": enc["validation"]}
    cols = [k for k in ("input_ids", "attention_mask", "token_type_ids")
            if k in tokenizer.model_input_names]
    out = {}
    for k, d in parts.items():
        if "label" in d.column_names:
            d = d.rename_column("label", "labels")
        d.set_format("torch", columns=cols + ["labels"])
        out[k] = d
    return out["train"], out["val"], out["test"]


def per_example_eval(model, loader, device):
    was_training = model.training
    model.eval()
    errs = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            errs.append((logits.argmax(1) != labels).float().cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(errs)


def run_one(name, run_idx, cfg, device, out_root):
    seed = cfg["seed_base"] + run_idx
    tag = cfg["model"].split("/")[-1]
    run_name = f"{name}_{tag}"
    run_dir = out_root / f"{run_name}_seed{seed}"
    if cfg.get("skip_existing") and (run_dir / "logs.npz").exists():
        print(f"[skip] {run_name}_seed{seed} already logged"); return run_name
    torch.manual_seed(seed); np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    tr, va, te = prepare(name, tokenizer, cfg, seed)
    coll = DataCollatorWithPadding(tokenizer)
    tr_l = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True, collate_fn=coll)
    va_l = DataLoader(va, batch_size=64, shuffle=False, collate_fn=coll)
    te_l = DataLoader(te, batch_size=64, shuffle=False, collate_fn=coll)
    sub = tr.select(range(min(cfg["m_trsub"], len(tr))))
    ts_l = DataLoader(sub, batch_size=64, shuffle=False, collate_fn=coll)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])

    L = {k: [] for k in ("val01", "test01", "trsub01",
                         "val_err", "te_err", "tr_err", "steps")}

    def snapshot(step):
        v = per_example_eval(model, va_l, device)
        e = per_example_eval(model, te_l, device)
        s = per_example_eval(model, ts_l, device)
        L["val01"].append(v); L["test01"].append(e); L["trsub01"].append(s)
        L["val_err"].append(v.mean()); L["te_err"].append(e.mean()); L["tr_err"].append(s.mean())
        L["steps"].append(step)

    snapshot(0)
    gstep = 0
    pbar = tqdm(range(cfg["n_epochs"]), desc=f"{name} seed={seed}", leave=False)
    for epoch in pbar:
        model.train()
        for batch in tr_l:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch).loss.backward()
            opt.step(); opt.zero_grad()
            gstep += 1
            if gstep % cfg["eval_every"] == 0:
                snapshot(gstep)
        pbar.set_postfix(step=gstep, val=f"{L['val_err'][-1]:.4f}",
                         test=f"{L['te_err'][-1]:.4f}")
    snapshot(gstep)

    tag = cfg["model"].split("/")[-1]
    run_name = f"{name}_{tag}"
    run_dir = out_root / f"{run_name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "logs.npz", **{k: np.asarray(v) for k, v in L.items()})
    meta = {**cfg, "dataset": name, "run_name": run_name, "seed": seed,
            "granularity": "step", "n_eval_points": len(L["steps"]),
            "m_val": len(va), "m_test": len(te), "m_trsub": len(sub),
            "n_params": sum(p.numel() for p in model.parameters())}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    with open(out_root / "manifest_transformer.csv", "a") as f:
        f.write(f"{run_name},{seed},{len(va)},{len(L['steps'])},{cfg['eval_every']},"
                f"{L['te_err'][-1]:.5f}\n")

    best = int(np.argmin(L["val_err"]))
    print(f"[{run_name} seed={seed}] evals={len(L['steps'])}, "
          f"final test err {L['te_err'][-1]:.4f}, "
          f"min val err {L['val_err'][best]:.4f} @ eval {best} (step {L['steps'][best]})")
    return run_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mrpc", choices=["mrpc", "rte"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-runs", type=int, default=None)
    ap.add_argument("--n-epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    for k in ("model", "n_runs", "n_epochs", "lr", "eval_every"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg["skip_existing"] = args.skip_existing
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    out_root = Path(__file__).resolve().parent / "runs"
    out_root.mkdir(parents=True, exist_ok=True)
    if not (out_root / "manifest_transformer.csv").exists():
        (out_root / "manifest_transformer.csv").write_text(
            "run_name,seed,m_val,n_eval_points,eval_every,final_test_err\n")

    run_name = None
    for i in range(cfg["n_runs"]):
        run_name = run_one(args.dataset, i, cfg, device, out_root)
    print(f"\nReplay with:\n  python3 experiments/phase1/replay_and_compare.py "
          f"--dataset {run_name}")


if __name__ == "__main__":
    main()
