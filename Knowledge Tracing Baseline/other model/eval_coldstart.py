"""冷启动评估：加载每折 best checkpoint，在测试集上推理一次，
按「预测第 k 个作答（历史 = k-1 题）」分桶计算 AUC / ACC。

口径（写论文时的定义）：
    前 k 题 = 用序列前 k-1 个作答预测第 k 个作答的准确率。
    k=1  即无任何历史的纯冷启动（只靠题目先验）；
    k=3  历史 2 题；k=5 历史 4 题；k=10 历史 9 题。
    总体指标与 main_baseline.py 的 *_results.txt 完全同源（同一批测试样本、
    同一批 checkpoint），可作交叉验证。

用法：
    python eval_coldstart.py --model_name akt --dataset assist09
    python eval_coldstart.py --model_name akt --dataset assist09 --folds 0   # 快速单折验证

原理：框架逐位输出 P[j] = 用 q[0..j] 预测 q[j+1]（所有模型对齐一致，UKT 在
内部补回首列后 [:, 1:]）。测试序列左零填充、真实长度 L，mask 有效区间
j ∈ [199-L, 198]，其中位置 j 预测的是第 m = j + L - 198 个作答。
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn import metrics
from tqdm import tqdm

import main_baseline as MB
from load_data import getLoader

KS = [1, 3, 5, 10]


def collect(model, loader, device):
    """返回 (pred, label, m)：测试集全部有效预测点及其动作序号 m（历史 = m-1）。"""
    model.eval()
    all_pred, all_label, all_m = [], [], []
    with torch.no_grad():
        for last_problem, last_ans, next_problem, next_ans, mask in tqdm(loader, desc='eval'):
            P, _ = model(last_problem, last_ans, next_problem, next_ans.long())
            P = P.clamp(1e-6, 1 - 1e-6)
            B, S = mask.shape
            j0 = mask.float().argmax(dim=1)                     # 每行第一个 True
            L = torch.where(mask.all(dim=1), torch.full_like(j0, S + 1), S - j0)
            m_mat = torch.arange(S, device=device).unsqueeze(0) + (L - (S - 1)).unsqueeze(1)
            sel = mask
            all_pred.append(P[sel].cpu().numpy())
            all_label.append(next_ans[sel].cpu().numpy())
            all_m.append(m_mat[sel].cpu().numpy())
    return np.concatenate(all_pred), np.concatenate(all_label), np.concatenate(all_m)


def auc_acc(pred, label):
    if len(np.unique(label)) < 2:
        return float('nan'), float('nan')
    return (metrics.roc_auc_score(label, pred),
            metrics.accuracy_score(label, (pred >= 0.5).astype(int)))


def main():
    ap = argparse.ArgumentParser(description='冷启动（前 k 题）评估')
    ap.add_argument('--model_name', type=str, required=True, choices=sorted(MB.MODELS.keys()))
    ap.add_argument('--dataset', type=str, default='assist09', choices=list(MB.mp2path.keys()))
    ap.add_argument('--folds', type=str, default='0,1,2,3,4')
    ap.add_argument('--batch_size', type=int, default=None)
    args = ap.parse_args()

    model_name, dataset = args.model_name, args.dataset
    folds = [int(x) for x in args.folds.split(',')]
    cfg = MB.MODELS[model_name]
    batch_size = args.batch_size or cfg['batch_size']
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    p = MB.mp2path[dataset]
    pro_max = 1 + int(max(pd.read_csv(p['ques_skill_path']).values[:, 0]))

    per_fold = {}          # fold -> {bucket: (auc, acc, n)}
    merged = {'pred': [], 'label': [], 'm': []}

    for fold in folds:
        ckpt = f'./{model_name.upper()}_{dataset}_{fold}_model.pkl'
        assert os.path.exists(ckpt), f'missing checkpoint: {ckpt}（先跑 main_baseline.py）'
        model = MB.build_model(model_name, pro_max, p['ques_skill_path'], p['train_path'], device)
        model.load_state_dict(torch.load(ckpt, map_location=device))

        loader = getLoader(pro_max, p['test_skill_path'], p['test_path'], batch_size,
                           False, 3, 200)
        pred, label, m = collect(model, loader, device)
        per_fold[fold] = {}
        per_fold[fold]['overall'] = (*auc_acc(pred, label), len(pred))
        for k in KS:
            sel = (m == k)
            per_fold[fold][k] = (*auc_acc(pred[sel], label[sel]), int(sel.sum()))
            merged['pred'].append(pred[sel]); merged['label'].append(label[sel]); merged['m'].append(m[sel])
        merged['pred'].append(pred); merged['label'].append(label); merged['m'].append(m)
        print(f'fold {fold}: overall AUC={per_fold[fold]["overall"][0]:.4f} '
              f'k1={per_fold[fold][1][0]:.4f} k3={per_fold[fold][3][0]:.4f} '
              f'k5={per_fold[fold][5][0]:.4f} k10={per_fold[fold][10][0]:.4f}')
        del model
        torch.cuda.empty_cache()

    # ---- 汇总：逐折平均（与主结果同口径）+ 五折合并 ----
    lines = [f'模型: {model_name.upper()} | 数据集: {dataset} | '
             f'冷启动口径: 用前 k-1 个作答预测第 k 个作答（k=1 即无历史）']
    # 总体（逐折平均）
    aucs = [per_fold[f]['overall'][0] for f in folds]
    accs = [per_fold[f]['overall'][1] for f in folds]
    lines.append(f'总体({len(folds)}折平均): AUC={np.mean(aucs):.4f} ACC={np.mean(accs):.4f}'
                 f'  <- 应与 *_results.txt 一致')
    for k in KS:
        aucs = [per_fold[f][k][0] for f in folds]
        accs = [per_fold[f][k][1] for f in folds]
        ns = [per_fold[f][k][2] for f in folds]
        lines.append(f'前{k:>2}题(k={k:>2}, 历史{k-1}): AUC={np.mean(aucs):.4f} '
                     f'ACC={np.mean(accs):.4f}  (每折样本≈{int(np.mean(ns))})')
    # 五折合并（样本池更大，AUC 更稳；写论文可二选一）
    P = np.concatenate(merged['pred']); Y = np.concatenate(merged['label']); M = np.concatenate(merged['m'])
    a, c = auc_acc(P, Y)
    lines.append(f'总体(五折合并): AUC={a:.4f} ACC={c:.4f}')
    for k in KS:
        sel = (M == k)
        a, c = auc_acc(P[sel], Y[sel])
        lines.append(f'前{k:>2}题(五折合并): AUC={a:.4f} ACC={c:.4f}  (n={int(sel.sum())})')

    out = f'./{model_name.upper()}_{dataset}_coldstart.txt'
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'结果已保存 -> {out}')


if __name__ == '__main__':
    main()
