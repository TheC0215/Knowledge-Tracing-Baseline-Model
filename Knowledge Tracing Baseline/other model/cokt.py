"""CoKT（Improving Knowledge Tracing with Collaborative Information）的基线框架适配版。

原始仓库：CoKT-main/models.py + modules.py。原实现依赖 Elasticsearch 做同伴交互检索，
本适配版保留 CoKT 的核心结构：
  - 题目表示 = 知识点均值嵌入 + 题目嵌入；
  - 同伴方向：对检索到的其他学生交互状态做多头注意力，并把作答/未作答拼接编码；
  - 自身方向：对当前学生历史状态按题目表示检索；
  - 两个方向经可学习权重融合后，与当前题目表示、当前状态一起预测；
  - 用 GRU 更新学生状态，预测使用更新前状态，因果性一致。

为了去掉 Elasticsearch 依赖并适配 pyKT 的五折协议，同伴检索替换为训练期在线维护的
状态库：每个训练 batch 前向后把当前学生的因果状态写入环形 buffer；验证/测试只读该
buffer，不写入，因此不会把验证/测试集答案泄漏进模型。检索分数由隐藏状态相似度、
知识点相似度和同题匹配组成，取 top-k 作为参考同伴。

接口与其它基线一致：
    P, _ = model(last_problem, last_ans, next_problem, next_ans)
    P[j] = 用 q[0..j] 预测 q[j+1] 的概率。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import valid_mask_from_pad


class _MLP(nn.Module):
    """原 modules.funcs：n_layer 个 ReLU 全连接 + Dropout + 输出层。"""

    def __init__(self, n_layer, hidden_dim, output_dim, dropout):
        super().__init__()
        self.lins = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layer)
        ])
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        for lin in self.lins:
            x = F.relu(lin(x))
        return self.out(self.dropout(x))


class _GRU(nn.Module):
    """原 modules.mygru：重置门/更新门 + tanh 候选状态。"""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.g_ir = nn.Linear(input_dim, hidden_dim)
        self.g_iz = nn.Linear(input_dim, hidden_dim)
        self.g_in = nn.Linear(input_dim, hidden_dim)
        self.g_hr = nn.Linear(hidden_dim, hidden_dim)
        self.g_hz = nn.Linear(hidden_dim, hidden_dim)
        self.g_hn = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, h):
        r_t = torch.sigmoid(self.g_ir(x) + self.g_hr(h))
        z_t = torch.sigmoid(self.g_iz(x) + self.g_hz(h))
        n_t = torch.tanh(self.g_in(x) + self.g_hn(h) * r_t)
        return (1 - z_t) * n_t + z_t * h


class CoKT(nn.Module):
    """CoKT 框架适配版。

    参数：
        pro_max / skill_max：题目数、知识点数；
        pro2skill：(pro_max, skill_max) 0/1 隶属矩阵；
        dim：状态维度（原仓库默认 48）；
        n_layer：各 MLP 隐藏层数；
        dropout：MLP dropout；
        heads：同伴注意力头数；
        peer_topk：每个位置检索的参考同伴数；
        peer_bank_size：训练期同伴状态库容量（环形覆盖）。
    """

    def __init__(self, pro_max, skill_max, pro2skill, dim=48, n_layer=1,
                 dropout=0.0, heads=4, peer_topk=10, peer_bank_size=2048,
                 max_seq=200):
        super().__init__()
        self.pro_max = pro_max
        self.skill_max = skill_max
        self.dim = dim
        self.heads = heads
        self.peer_topk = peer_topk
        self.peer_bank_size = peer_bank_size
        self.max_seq = max_seq

        p2s = torch.as_tensor(pro2skill, dtype=torch.float32)
        assert p2s.shape == (pro_max, skill_max), \
            f'pro2skill 形状应为 ({pro_max}, {skill_max})，实际 {tuple(p2s.shape)}'
        self.register_buffer('pro2skill', p2s)

        # 原实现：concept_emb 去掉全 0 前缀，prob_emb 去掉全 0 前缀；这里直接使用
        # 完整 id 空间，id 0 的表示由 pro2skill[0] 自然决定（通常为全 0）。
        self.concept_emb = nn.Parameter(torch.randn(skill_max, dim))
        self.prob_emb = nn.Parameter(torch.randn(pro_max, dim))

        self.predictor = _MLP(n_layer, 9 * dim, 1, dropout)
        self.gru_cell = _GRU(4 * dim, dim)

        self.bg_emb = nn.ModuleList([
            nn.Linear(3 * dim, dim) for _ in range(heads)
        ])
        self.batch_emb = nn.ModuleList([
            nn.Linear(3 * dim, dim) for _ in range(heads)
        ])
        self.bg_integrate = _MLP(n_layer, 6 * dim, 6 * dim, dropout)
        self.his_integrate = _MLP(n_layer, 2 * dim, 6 * dim, dropout)
        self.direction_weight = nn.Parameter(torch.randn(2, 1))
        self.in_map = _MLP(n_layer, 10 * dim, 4 * dim, dropout)
        self.heads_map = nn.Parameter(torch.randn(heads, 1))

        # 训练期同伴状态库。全部注册为 buffer，随 checkpoint 保存/加载，
        # 保证 main_baseline.py 的最佳模型选择与 eval_coldstart.py 的口径一致。
        self.register_buffer('peer_states', torch.zeros(peer_bank_size, dim))
        self.register_buffer('peer_skill_emb', torch.zeros(peer_bank_size, dim))
        self.register_buffer('peer_problem_ids', torch.zeros(peer_bank_size, dtype=torch.long))
        self.register_buffer('peer_responses', torch.zeros(peer_bank_size))
        self.register_buffer('peer_signatures', torch.zeros(peer_bank_size, dtype=torch.long))
        self.register_buffer('peer_valid', torch.zeros(peer_bank_size, dtype=torch.bool))
        self.register_buffer('peer_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('peer_ptr', torch.tensor(0, dtype=torch.long))

        # 仅训练时使用：保存当前 batch 的因果状态，optimizer.step() 后写库。
        self._pending_peer = []

    def _problem_repr(self, problem_ids):
        """题目表示 v = [mean(concept_emb over skills), prob_emb]。"""
        prob_rep = self.prob_emb[problem_ids]
        skill_weight = self.pro2skill[problem_ids]              # (..., skill_max)
        skill_count = skill_weight.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_concept = torch.matmul(skill_weight, self.concept_emb) / skill_count
        return torch.cat([mean_concept, prob_rep], dim=-1)       # (..., 2*dim)

    @staticmethod
    def _sample_signatures(next_problem, next_ans):
        """用首个真实题目 id 作为低碰撞排除签名。

        不能把答案或整条序列哈希后用于检索屏蔽，否则未来答案会通过签名影响历史预测。
        首题相同的学生会被一起排除，只是少几个候选同伴，不会造成信息泄漏。
        """
        valid = valid_mask_from_pad(next_problem)
        B, S = next_problem.shape
        pos = torch.arange(S, device=next_problem.device).unsqueeze(0).expand(B, S)
        first = pos.masked_fill(~valid, S).min(dim=1).values.clamp_max(S - 1)
        return next_problem.gather(1, first.unsqueeze(1)).squeeze(1).long()

    def _retrieve_peers(self, h, v, problem_ids, signatures, n_peer):
        """返回 top-k 同伴索引 (B, K)；状态库为空时返回 None。"""
        if n_peer == 0:
            return None
        states = self.peer_states[:n_peer]
        skill_emb = self.peer_skill_emb[:n_peer]
        hidden_sim = F.normalize(h, dim=-1) @ F.normalize(states, dim=-1).transpose(0, 1)
        skill_sim = F.normalize(v[:, :self.dim], dim=-1) @ \
            F.normalize(skill_emb, dim=-1).transpose(0, 1)
        same_problem = (problem_ids.unsqueeze(1) ==
                        self.peer_problem_ids[:n_peer].unsqueeze(0)).float()
        scores = hidden_sim + skill_sim + 2.0 * same_problem

        same_sample = signatures.unsqueeze(1) == self.peer_signatures[:n_peer].unsqueeze(0)
        valid = self.peer_valid[:n_peer].unsqueeze(0)
        scores = scores.masked_fill((~valid) | same_sample, -1e9)
        k = min(self.peer_topk, n_peer)
        return scores.topk(k, dim=1).indices

    def _peer_context(self, h, v, problem_ids, signatures, n_peer):
        """同伴方向：多头注意力 + 作答/未作答交互编码。"""
        idx = self._retrieve_peers(h, v, problem_ids, signatures, n_peer)
        if idx is None:
            return h.new_zeros(h.shape[0], 6 * self.dim)

        peer_h = self.peer_states[idx]                           # (B, K, d)
        peer_prob = self.peer_problem_ids[idx]
        peer_v = self._problem_repr(peer_prob)                   # (B, K, 2d)
        all_hidden_v = torch.cat([peer_h, peer_v], dim=-1)       # (B, K, 3d)
        peer_r = self.peer_responses[idx].unsqueeze(-1)
        bg_context = torch.cat([
            all_hidden_v * peer_r,
            all_hidden_v * (1.0 - peer_r)
        ], dim=-1)                                               # (B, K, 6d)

        # 同一样本可能把状态库写满，top-k 后需要再次剔除无效项。
        selected_valid = self.peer_valid[idx] & \
            (signatures.unsqueeze(1) != self.peer_signatures[idx])

        hidden_v = torch.cat([h, v], dim=-1).unsqueeze(1)        # (B, 1, 3d)
        heads = []
        for i in range(self.heads):
            q = self.batch_emb[i](hidden_v)
            k = self.bg_emb[i](all_hidden_v)
            attn = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.dim)
            attn = attn.masked_fill(~selected_valid.unsqueeze(1), -1e9)
            weight = F.softmax(attn, dim=-1)
            weight = weight * selected_valid.unsqueeze(1).float()
            weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            heads.append(torch.matmul(weight, bg_context))       # (B, 1, 6d)

        heads_tensor = torch.cat(heads, dim=1)                   # (B, H, 6d)
        heads_tensor = heads_tensor.transpose(1, 2)              # (B, 6d, H)
        return torch.matmul(heads_tensor, self.heads_map).squeeze(-1)

    def _history_context(self, v, h_list, resp_list, v_list, hist_valid):
        """自身方向：用当前题目表示检索当前学生的历史状态。"""
        h_tensors = torch.stack(h_list, dim=1)                  # (B, t+1, d)
        resp = torch.stack(resp_list, dim=1).float()            # (B, t+1)
        v_tensors = torch.stack(v_list, dim=1)                  # (B, t+1, 2d)
        valid = torch.stack(hist_valid, dim=1)                  # (B, t+1)

        hr_cat = torch.cat([
            h_tensors * resp.unsqueeze(-1),
            h_tensors * (1.0 - resp).unsqueeze(-1)
        ], dim=-1)                                               # (B, t+1, 2d)
        attn = torch.matmul(v.unsqueeze(1), v_tensors.transpose(1, 2)) / \
            math.sqrt(2 * self.dim)
        attn = attn.masked_fill(~valid.unsqueeze(1), -1e9)
        weight = F.softmax(attn, dim=-1)
        weight = weight * valid.unsqueeze(1).float()
        weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.matmul(weight, hr_cat).squeeze(1)           # (B, 2d)

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        B, full_S = next_problem.shape
        device = next_problem.device
        valid_full = valid_mask_from_pad(next_problem)
        # 框架左侧零填充；把 batch 内全为 padding 的前缀裁掉，显著缩短短序列数据集的循环。
        leading_pad = int((~valid_full).all(dim=0).long().sum().item())
        if leading_pad > 0:
            next_problem = next_problem[:, leading_pad:]
            next_ans = next_ans[:, leading_pad:]
            valid_full = valid_full[:, leading_pad:]
        S = next_problem.shape[1]
        valid = valid_full
        signatures = self._sample_signatures(next_problem, next_ans)
        n_peer = int(self.peer_count.item())

        h = torch.zeros(B, self.dim, device=device)
        # 原仓库 update_hidden/cell_prop 用「不含同伴上下文」的 GRU 生成背景状态；
        # 这里同步维护一条 bank_h，供同伴库使用，避免把主路径的同伴信息回灌进库。
        bank_h = torch.zeros(B, self.dim, device=device)
        zero_v = torch.zeros(B, 2 * self.dim, device=device)
        h_list = [h]
        resp_list = [torch.zeros(B, dtype=torch.long, device=device)]
        v_list = [zero_v]
        hist_valid = [torch.ones(B, dtype=torch.bool, device=device)]

        outputs = []
        self._pending_peer = []
        for t in range(S):
            q = next_problem[:, t]
            a = next_ans[:, t].float()
            is_real = valid[:, t]
            v = self._problem_repr(q)

            if bool(is_real.any()):
                bg = self._peer_context(h, v, q, signatures, n_peer)
                his = self._history_context(v, h_list, resp_list, v_list, hist_valid)
                direction_stack = torch.stack([
                    self.bg_integrate(bg), self.his_integrate(his)
                ], dim=-1)                                       # (B, 6d, 2)
                direction_weight = F.softmax(self.direction_weight, dim=0)
                peer = torch.matmul(direction_stack, direction_weight).squeeze(-1)

                predict_x = torch.cat([peer, v, h], dim=-1)       # (B, 9d)
                prob = torch.sigmoid(self.predictor(predict_x).squeeze(-1))

                resp_t = a.unsqueeze(-1).repeat(1, 2 * self.dim)
                re_resp_t = (1.0 - a).unsqueeze(-1).repeat(1, 2 * self.dim)
                v_resp = torch.cat([v * resp_t, v * re_resp_t], dim=-1)
                gru_in = self.in_map(torch.cat([peer, v_resp], dim=-1))
                new_h = self.gru_cell(gru_in, h)
                h = torch.where(is_real.unsqueeze(-1), new_h, h)

                # 背景状态库走原仓库 cell_prop 的无同伴路径。
                bank_new_h = self.gru_cell(v_resp, bank_h)
                bank_h = torch.where(is_real.unsqueeze(-1), bank_new_h, bank_h)

                if self.training and bool(is_real.any()):
                    self._pending_peer.append((
                        bank_h[is_real].detach(),
                        v[is_real, :self.dim].detach(),
                        q[is_real].detach(),
                        a[is_real].detach(),
                        signatures[is_real].detach()
                    ))
            else:
                prob = h.new_full((B,), 0.5)

            prob = torch.where(is_real, prob, torch.full_like(prob, 0.5))
            outputs.append(prob)

            # 无效 padding 位也追加占位，但历史注意力会把它们屏蔽掉。
            h_list.append(h)
            resp_list.append((a * is_real.float()).long())
            v_list.append(v * is_real.unsqueeze(-1).float())
            hist_valid.append(is_real)

        P = torch.stack(outputs, dim=1)
        if leading_pad > 0:
            P_full = torch.full((B, full_S), 0.5, device=device, dtype=P.dtype)
            P_full[:, leading_pad:] = P
            P = P_full
        return P, None

    @torch.no_grad()
    def update_peer_bank(self):
        """训练 batch 的 optimizer.step() 后调用；把当前 batch 的因果状态写入环形库。"""
        if not self._pending_peer:
            return
        states, skill_emb, problem_ids, responses, signatures = [
            torch.cat(items, dim=0) for items in zip(*self._pending_peer)
        ]
        self._pending_peer = []
        n = states.shape[0]
        if n == 0:
            return
        if n > self.peer_bank_size:
            states, skill_emb = states[-self.peer_bank_size:], skill_emb[-self.peer_bank_size:]
            problem_ids = problem_ids[-self.peer_bank_size:]
            responses = responses[-self.peer_bank_size:]
            signatures = signatures[-self.peer_bank_size:]
            n = self.peer_bank_size

        ptr = int(self.peer_ptr.item())
        idx = (torch.arange(n, device=states.device) + ptr) % self.peer_bank_size
        self.peer_states[idx] = states
        self.peer_skill_emb[idx] = skill_emb
        self.peer_problem_ids[idx] = problem_ids.long()
        self.peer_responses[idx] = responses.float()
        self.peer_signatures[idx] = signatures.long()
        self.peer_valid[idx] = True
        self.peer_ptr.fill_((ptr + n) % self.peer_bank_size)
        self.peer_count.fill_(min(int(self.peer_count.item()) + n, self.peer_bank_size))
