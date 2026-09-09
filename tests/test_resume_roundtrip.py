"""Pause/resume state roundtrip: the exact dict shape joint_vib.py saves must
restore model, optimizer, scheduler, and scaler to identical state."""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from torch.cuda.amp import GradScaler


def _step(model, opt, sched):
    x = torch.randn(4, 3)
    loss = model(x).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()


def test_resume_state_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    sched = lr_sched.CosineAnnealingLR(opt, T_max=10)
    scaler = GradScaler(enabled=False)
    for _ in range(3):
        _step(model, opt, sched)

    path = tmp_path / "run_resume.pt"
    torch.save({
        "pipeline": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_acc": 0.5,
        "epoch": 3,
    }, path)

    model2 = nn.Linear(3, 2)
    opt2 = optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = lr_sched.CosineAnnealingLR(opt2, T_max=10)
    scaler2 = GradScaler(enabled=False)
    state = torch.load(path, weights_only=False)
    model2.load_state_dict(state["pipeline"])
    opt2.load_state_dict(state["optimizer"])
    sched2.load_state_dict(state["scheduler"])
    scaler2.load_state_dict(state["scaler"])

    assert state["epoch"] == 3 and state["best_val_acc"] == 0.5
    for k in model.state_dict():
        assert torch.equal(model.state_dict()[k], model2.state_dict()[k])
    assert sched.state_dict() == sched2.state_dict()
    assert opt.state_dict()["param_groups"] == opt2.state_dict()["param_groups"]

    # Continued training must be identical from both instances.
    torch.manual_seed(1); _step(model, opt, sched)
    torch.manual_seed(1); _step(model2, opt2, sched2)
    for k in model.state_dict():
        assert torch.equal(model.state_dict()[k], model2.state_dict()[k])
