"""
Stage-Specialist Splitter & Progress-Aware Stage Router Trainer (Policy #4).

Solves the primary ECM 2027 leaderboard bottleneck:
  - Subtasks 1-3 (Open lid, Remove old disk, Place in box): ~0% - 35% of episode
  - Subtask 4 (Wipe Chamber - 6/13 pts = 46% of score!):    ~30% - 75% of episode (5% overlap)
  - Subtasks 5-6 (Install replacement disk + Close lid):    ~70% - 100% of episode (5% overlap)

Trains a lightweight PyTorch MLP Stage Router on (observation.state[77], normalized_progress)
so at inference time, `src/policy_server.py` routes smoothly from Expert A -> Expert B -> Expert C
monotonically (matching the simulator's sequential stage gating).
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class StageRouterMLP(nn.Module):
    """Lightweight monotonic stage classifier: (77-dim joint_pos + 1-dim progress) -> 3 stages."""

    def __init__(self, state_dim: int = 77, hidden_dim: int = 256, num_stages: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_stages),
        )

    def forward(self, state: torch.Tensor, progress: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, progress], dim=-1)
        return self.net(x)


def collect_router_samples(
    episode_dirs: List[Path],
    split_a_end: float = 0.35,
    split_b_end: float = 0.72,
    stride: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ps, ys = [], [], []
    for ep_dir in episode_dirs:
        parquets = list(ep_dir.glob("data/**/*.parquet"))
        if not parquets:
            continue
        tbl = pq.read_table(parquets[0])
        if "observation.state" not in tbl.column_names:
            continue
        states = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
        if float(states.std(axis=0).max()) < 1e-4:
            continue
        n = len(states)
        idx = np.arange(0, n, stride)
        prog = (idx / max(n - 1, 1)).astype(np.float32)
        labels = np.where(prog < split_a_end, 0, np.where(prog < split_b_end, 1, 2)).astype(np.int64)
        xs.append(states[idx])
        ps.append(prog[:, None])
        ys.append(labels)

    return np.concatenate(xs, axis=0), np.concatenate(ps, axis=0), np.concatenate(ys, axis=0)


def train_stage_router(
    episode_dirs: List[Path],
    out_path: Path,
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> None:
    X, P, Y = collect_router_samples(episode_dirs)
    print(f"[StageRouter] Collected {len(X)} frames across {len(episode_dirs)} episodes.")
    print(f"[StageRouter] Class counts: A={int((Y == 0).sum())}, B(Wipe)={int((Y == 1).sum())}, C(Install)={int((Y == 2).sum())}")

    mean = X.mean(axis=0)
    std = np.clip(X.std(axis=0), 1e-5, None)
    X_norm = (X - mean) / std

    ds = TensorDataset(torch.from_numpy(X_norm), torch.from_numpy(P), torch.from_numpy(Y))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StageRouterMLP(state_dim=X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    model.train()
    for ep in range(epochs):
        total_loss, correct, total = 0.0, 0, 0
        for bx, bp, by in dl:
            bx, bp, by = bx.to(device), bp.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx, bp)
            loss = crit(logits, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(by)
            correct += int((logits.argmax(dim=-1) == by).sum().item())
            total += len(by)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  Epoch {ep + 1:02d}/{epochs} | loss={total_loss / total:.4f} | acc={100.0 * correct / total:.2f}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "state_dim": int(X.shape[1]),
            "state_mean": mean,
            "state_std": std,
            "expected_episode_steps": 6500,
        },
        out_path,
    )
    print(f"[StageRouter] Saved router checkpoint to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train StageRouterMLP on LeRobot v3.0 episode folders")
    parser.add_argument("--raw-root", type=str, required=True, help="Root containing Roco_ChamberTask_LeRobot_v30/batch*")
    parser.add_argument("--out", type=str, required=True, help="Output path for stage_router.pt")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    ep_dirs = sorted([p for p in raw_root.glob("batch*/ChamberServiceTask_*") if p.is_dir()])
    assert len(ep_dirs) > 0, f"No episode dirs found under {raw_root}"
    train_stage_router(ep_dirs, Path(args.out), epochs=args.epochs)


if __name__ == "__main__":
    main()
