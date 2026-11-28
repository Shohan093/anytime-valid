"""Phase 1 — Train + log per-example losses for stopping-criterion replay.

Harder-regime version: adds CIFAR-10 (clean and with symmetric label noise)
to induce strong overfitting, where the guaranteed stopping rule should fire
and save compute. Novelty is the stopping algorithm, so architectures stay simple.

Local run:
    python3 experiments/phase1/train_and_log.py --dataset cifar10
    python3 experiments/phase1/train_and_log.py --dataset cifar10_noisy

Dependencies: torch, torchvision, scikit-learn, numpy, pandas
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

CONFIG = dict(
    n_runs=5, batch_size=128, lr=1e-3,
    train_frac=0.7, val_frac=0.15, test_frac=0.15,
    m_trsub=2000, seed_base=123, label_noise=0.0,
)

DATASETS = {
    "mnist":         dict(n_epochs=100, train_size=10000, dropout=0.0, mlp_hidden=None,      label_noise=0.0),
    "digits":        dict(n_epochs=200, train_size=None,  dropout=0.0, mlp_hidden=(256,128), label_noise=0.0),
    "cifar10":       dict(n_epochs=100, train_size=10000, dropout=0.0, mlp_hidden=None,      label_noise=0.0),
    "cifar10_noisy": dict(n_epochs=100, train_size=10000, dropout=0.0, mlp_hidden=None,      label_noise=0.2),
}


class SmallCNN(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.flatten(1)
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(self.drop(x))


class CifarCNN(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))   # 32->16
        x = self.pool(torch.relu(self.conv2(x)))   # 16->8
        x = self.pool(torch.relu(self.conv3(x)))   # 8->4
        x = x.flatten(1)
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(self.drop(x))


class MLP(nn.Module):
    def __init__(self, in_dim=64, hidden=(256, 128), n_classes=10, dropout=0.0):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_dataset(name, root):
    if name == "mnist":
        from torchvision import datasets
        ds = datasets.MNIST(root=str(root), train=True, download=True)
        X = ds.data.numpy().astype(np.float32)[:, None] / 255.0
        return X, ds.targets.numpy().astype(np.int64), "cnn"
    if name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        return (d.data / 16.0).astype(np.float32), d.target.astype(np.int64), "mlp"
    if name in ("cifar10", "cifar10_noisy"):
        from torchvision import datasets
        ds = datasets.CIFAR10(root=str(root), train=True, download=True)
        X = ds.data.astype(np.float32) / 255.0       # (n,32,32,3)
        X = X.transpose(0, 3, 1, 2)                  # (n,3,32,32)
        return X, np.array(ds.targets).astype(np.int64), "cifar_cnn"
    raise ValueError(name)


def add_label_noise(y, frac, n_classes, seed):
    """Symmetric label noise: flip `frac` of labels to a uniform other class."""
    if frac <= 0:
        return y
    rng = np.random.RandomState(seed)
    y = y.copy()
    n_flip = int(round(frac * len(y)))
    idx = rng.choice(len(y), n_flip, replace=False)
    for i in idx:
        y[i] = rng.choice([c for c in range(n_classes) if c != y[i]])
    return y


def split(X, y, cfg, seed):
    if cfg["train_size"] is not None and cfg["train_size"] < len(X):
        X, _, y, _ = train_test_split(X, y, train_size=cfg["train_size"],
                                      stratify=y, random_state=seed)
    tf, vf, ef = cfg["train_frac"], cfg["val_frac"], cfg["test_frac"]
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=ef / (tf + vf + ef),
                                              stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=vf / (tf + vf),
                                              stratify=y_tv, random_state=seed)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


def build_model(kind, cfg):
    if kind == "cnn":
        return SmallCNN(cfg["dropout"])
    if kind == "cifar_cnn":
        return CifarCNN(cfg["dropout"])
    return MLP(in_dim=64, hidden=cfg["mlp_hidden"], dropout=cfg["dropout"])


def per_example_eval(model, loader, device, crit_none):
    errs, ces = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            errs.append((logits.argmax(1) != yb).float().cpu().numpy())
            ces.append(crit_none(logits, yb).cpu().numpy())
    return np.concatenate(errs), np.concatenate(ces)


def run_one(name, run_idx, cfg, device, out_root, data_root):
    seed = cfg["seed_base"] + run_idx
    tag = cfg.get("run_tag") or ""
    run_name = f"{name}_{tag}" if tag else name
    run_dir = out_root / f"{run_name}_seed{seed}"
    if cfg.get("skip_existing") and (run_dir / "logs.npz").exists():
        print(f"[skip] {run_dir.name} already logged")
        return
    torch.manual_seed(seed); np.random.seed(seed)
    X, y, kind = load_dataset(name, data_root)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y, cfg, seed)
    ytr = add_label_noise(ytr, cfg["label_noise"], n_classes=10, seed=seed)

    m_trsub = min(cfg["m_trsub"], len(Xtr))
    sub = np.random.RandomState(seed).choice(len(Xtr), m_trsub, replace=False)
    Xts, yts = Xtr[sub], ytr[sub]

    mk = lambda Xa, ya, sh: DataLoader(TensorDataset(torch.tensor(Xa), torch.tensor(ya)),
                                       batch_size=cfg["batch_size"], shuffle=sh)
    tr_l = mk(Xtr, ytr, True)
    va_l, ts_l, te_l = mk(Xva, yva, False), mk(Xts, yts, False), mk(Xte, yte, False)

    model = build_model(kind, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    crit_mean = nn.CrossEntropyLoss()
    crit_none = nn.CrossEntropyLoss(reduction="none")

    L = {k: [] for k in ("val01", "trsub01", "test01",
                         "val_err", "tr_err", "te_err", "val_ce", "tr_ce", "te_ce")}
    pbar = tqdm(range(cfg["n_epochs"]), desc=f"{run_name} seed={seed}", leave=False)
    for epoch in pbar:
        model.train()
        for xb, yb in tr_l:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit_mean(model(xb), yb).backward(); opt.step()
        v01, vce = per_example_eval(model, va_l, device, crit_none)
        s01, sce = per_example_eval(model, ts_l, device, crit_none)
        e01, ece = per_example_eval(model, te_l, device, crit_none)
        L["val01"].append(v01); L["trsub01"].append(s01); L["test01"].append(e01)
        L["val_err"].append(v01.mean()); L["tr_err"].append(s01.mean()); L["te_err"].append(e01.mean())
        L["val_ce"].append(vce.mean()); L["tr_ce"].append(sce.mean()); L["te_ce"].append(ece.mean())
        pbar.set_postfix(val=f"{v01.mean():.4f}", test=f"{e01.mean():.4f}")

    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "logs.npz", **{k: np.asarray(v) for k, v in L.items()})
    meta = {**cfg, "dataset": name, "run_name": run_name, "seed": seed,
            "n_params": sum(p.numel() for p in model.parameters()),
            "m_val": len(yva), "m_test": len(yte), "m_trsub": m_trsub}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    with open(out_root / "manifest.csv", "a") as f:
        f.write(f"{run_name},{seed},{len(yva)},{cfg['n_epochs']},{cfg['label_noise']},{L['te_err'][-1]:.5f}\n")
    print(f"[{run_name} seed={seed}] final test err {L['te_err'][-1]:.4f}, "
          f"min val err {min(L['val_err']):.4f} @ epoch {int(np.argmin(L['val_err']))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits", choices=list(DATASETS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-runs", type=int, default=None)
    ap.add_argument("--label-noise", type=float, default=None)
    ap.add_argument("--n-epochs", type=int, default=None)
    ap.add_argument("--train-size", type=int, default=None)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = {**CONFIG, **DATASETS[args.dataset]}
    if args.n_runs is not None:     cfg["n_runs"] = args.n_runs
    if args.label_noise is not None: cfg["label_noise"] = args.label_noise
    if args.n_epochs is not None:    cfg["n_epochs"] = args.n_epochs
    if args.train_size is not None:  cfg["train_size"] = args.train_size
    cfg["skip_existing"] = args.skip_existing
    cfg["run_tag"] = args.run_tag

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and args.dataset.startswith("cifar"):
        print("WARNING: CIFAR on CPU is slow; consider --device cuda or Kaggle.")

    base = Path(__file__).resolve().parents[2]
    out_root = Path(__file__).resolve().parent / "runs"
    out_root.mkdir(parents=True, exist_ok=True)
    if not (out_root / "manifest.csv").exists():
        (out_root / "manifest.csv").write_text(
            "dataset,seed,m_val,n_epochs,label_noise,final_test_err\n")

    for i in range(cfg["n_runs"]):
        run_one(args.dataset, i, cfg, device, out_root, base / "data")


if __name__ == "__main__":
    main()
