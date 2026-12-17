"""新增模型的形状/反向冒烟测试（不依赖数据文件，用随机张量）。

用法： python smoke_test.py [dygkt|rigl|cokt|coskt|all] [--cpu]
"""
import sys
import torch
import torch.nn as nn
import pandas as pd

import main_baseline as MB
from gkt import build_pro2skill

DEV = torch.device('cpu' if '--cpu' in sys.argv else ('cuda:0' if torch.cuda.is_available() else 'cpu'))
DATASET = 'assist09'
QS = MB.mp2path[DATASET]['ques_skill_path']
TRAIN = MB.mp2path[DATASET]['train_path']
pro_max = 1 + int(pd.read_csv(QS).values[:, 0].max())
pro2skill, _, skill_max = build_pro2skill(QS)
print(f'device={DEV} pro_max={pro_max} skill_max={skill_max}')

names = [a for a in sys.argv[1:] if a in ('dygkt', 'rigl', 'cokt', 'coskt')] or ['dygkt', 'rigl', 'cokt', 'coskt']
torch.manual_seed(0)

def make_batch(B=8, T=199):
    lens = torch.randint(10, T, (B,))
    q = torch.zeros(B, T, dtype=torch.long)
    a = torch.zeros(B, T, dtype=torch.long)
    for i, L in enumerate(lens):
        q[i, -L:] = torch.randint(0, pro_max, (L,))
        a[i, -L:] = torch.randint(0, 2, (L,))
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, L in enumerate(lens):
        mask[i, -(L - 1):] = True
    lp, la, nq, na = q[:, :-1].to(DEV), a[:, :-1].to(DEV), q[:, 1:].to(DEV), a[:, 1:].float().to(DEV)
    return lp, la, nq, na, mask[:, 1:].to(DEV)

for name in names:
    model = MB.build_model(name, pro_max, QS, TRAIN, DEV)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=MB.MODELS[name]['lr'])
    crit = nn.BCELoss()
    lp, la, nq, na, mk = make_batch()
    model.train()
    P, _ = model(lp, la, nq, na)
    assert P.shape == (lp.shape[0], lp.shape[1]), f'{name}: P shape {tuple(P.shape)}'
    assert torch.isfinite(P).all(), f'{name}: P 含 NaN/Inf'
    loss = crit(torch.masked_select(P, mk), torch.masked_select(na, mk))
    aux = getattr(model, 'aux_loss', None)
    if aux is not None:
        loss = loss + aux
        model.aux_loss = None
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    opt.step()
    if hasattr(model, 'update_peer_bank'):
        model.update_peer_bank()
    model.eval()
    with torch.no_grad():
        P2, _ = model(lp, la, nq, na)
    print(f'[{name}] params={n_par/1e6:.2f}M  loss={loss.item():.4f}  grad_sum={gnorm:.3f}  '
          f'P(mean)={P2.mean().item():.4f}  P(range)=[{P2.min().item():.3f},{P2.max().item():.3f}]')
print('SMOKE OK')
