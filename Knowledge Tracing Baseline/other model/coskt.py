"""CoSKT（Collaborative Self-supervised Learning for Knowledge Tracing, IEEE TLT 2024）
的基线框架适配版。

原始仓库：lucky7-code/CoSKT（models/CoSKT.py + neighborhood_retrieval.py + evaluation/run.py）。
原文四个核心组件（本适配版全部保留，见各函数注释）：
  1) 个体知识状态：intra = LSTM(cat([Q*resp, Q*(1-resp)]))，Q 为题目嵌入、resp 为作答；
  2) 相似学生检索：按「题目/技能作答经历的重合率(overlap rate)」取 top-k 相似学生；
  3) 邻域共性知识状态：多头注意力把相似学生状态聚合成 common state，
     同时得到相似学生对目标题的「期望作答 expected response」；
  4) 自监督一致性：把 common state 与 individual state 当作一对正样本做 SimCLR 对比
     （温度 0.4），鼓励两者表示一致；
  5) 门控融合：g=sigmoid(Wg[individual, common])，s=g*individual+(1-g)*common，
     再与期望作答一起经 W_o / fc 预测目标题答对概率。

与原版的差异（框架适配所需，语义等价）：
  - 原版依赖离线 pickle 的「相似学生邻接表」(neighborhood_retrieval.py)。本框架是 pyKT
    五折协议、无法使用跨折预检索，故改为训练期在线维护的环形状态库：每个训练 batch
    前向时把当前学生的因果状态写入库，验证/测试只读不写，杜绝答案泄漏。
  - 原版 overlap rate 用离散集合的 Jaccard 重合率（不可微、需离线全表扫描）。在线版用
    「历史题目嵌入均值相似度 + 当前题嵌入相似度 + 状态相似度」作为其可微近似。
  - 原版输出是题目级 num_ques 维 logits；本框架统一为二分类答对概率（sigmoid 标量）。

接口与其它基线一致：
    P, _ = model(last_problem, last_ans, next_problem, next_ans)
    P[j] = 用 q[0..j] 的历史预测题目 q[j+1] 的作答概率。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import valid_mask_from_pad


class CoSKT(nn.Module):
    def __init__(self, pro_max, skill_max, pro2skill, hidden_dim=80, num_heads=8,
                 peer_topk=18, peer_bank_size=1024, cl_weight=0.1,
                 temperature=0.4, max_seq=200):
        super().__init__()
        self.pro_max = pro_max
        self.skill_max = skill_max
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        assert hidden_dim % num_heads == 0, 'hidden_dim 必须能被 num_heads 整除'
        self.head_dim = hidden_dim // num_heads
        self.peer_topk = peer_topk
        self.peer_bank_size = peer_bank_size
        self.cl_weight = cl_weight
        self.temperature = temperature
        self.max_seq = max_seq

        # 兼容性：接口与主脚本其它模型一致，接收但本适配版用题目嵌入承载技能重合信息。
        p2s = torch.as_tensor(pro2skill, dtype=torch.float32)
        assert p2s.shape == (pro_max, skill_max), \
            f'pro2skill 形状应为 ({pro_max}, {skill_max})，实际 {tuple(p2s.shape)}'
        self.register_buffer('pro2skill', p2s)

        # ---- (1) 个体知识状态 ----
        self.emb_q = nn.Embedding(pro_max + 1, hidden_dim)
        # 逐时间步调用，用 LSTMCell（输入/隐藏均为 2D），与逐位维护状态库的循环一致
        self.lstm = nn.LSTMCell(2 * hidden_dim, hidden_dim)

        # ---- (3) 邻域共性状态的多头注意力（手写，便于二次 mask 与二次归一）----
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_attn_o = nn.Linear(hidden_dim, hidden_dim)

        # ---- (5) 门控融合 + 预测 ----
        self.W_g = nn.Linear(2 * hidden_dim, hidden_dim)
        self.r_proj = nn.Linear(1, hidden_dim)         # 期望作答标量 -> hidden
        self.W_o = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

        # ---- (4) 自监督投影头（SimCLR：Linear->SELU->Linear）----
        self.project = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.SELU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )

        # ---- 在线相似学生状态库（全部注册为 buffer，随 checkpoint 保存/加载）----
        self.register_buffer('peer_states', torch.zeros(peer_bank_size, hidden_dim))       # 因果个体状态
        self.register_buffer('peer_hist_emb', torch.zeros(peer_bank_size, hidden_dim))     # 历史题目嵌入均值(overlap)
        self.register_buffer('peer_q_emb', torch.zeros(peer_bank_size, hidden_dim))        # 当前题嵌入
        self.register_buffer('peer_resp', torch.zeros(peer_bank_size))                     # 当前题作答 0/1
        self.register_buffer('peer_qid', torch.zeros(peer_bank_size, dtype=torch.long))    # 当前题 id
        self.register_buffer('peer_signatures', torch.zeros(peer_bank_size, dtype=torch.long))
        self.register_buffer('peer_valid', torch.zeros(peer_bank_size, dtype=torch.bool))
        self.register_buffer('peer_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('peer_ptr', torch.tensor(0, dtype=torch.long))

        self._pending_peer = []
        self.aux_loss = None

    @staticmethod
    def _signatures(next_problem):
        """用首个真实题目 id 作为排除签名（低碰撞）；不看答案，避免未来信息泄漏。"""
        valid = valid_mask_from_pad(next_problem)
        B, S = next_problem.shape
        pos = torch.arange(S, device=next_problem.device).unsqueeze(0).expand(B, S)
        first = pos.masked_fill(~valid, S).min(dim=1).values.clamp_max(S - 1)
        return next_problem.gather(1, first.unsqueeze(1)).squeeze(1).long()

    def _retrieve(self, intra, hist_emb, q_emb, qid, signatures, n_peer):
        """overlap 近似检索：历史重合 + 当前题相似 + 状态相似，取 top-k 相似学生。"""
        if n_peer == 0:
            return None, None
        states = self.peer_states[:n_peer]
        hist = self.peer_hist_emb[:n_peer]
        pq = self.peer_q_emb[:n_peer]

        hist_sim = F.normalize(hist_emb, dim=-1) @ F.normalize(hist, dim=-1).transpose(0, 1)
        q_sim = F.normalize(q_emb, dim=-1) @ F.normalize(pq, dim=-1).transpose(0, 1)
        state_sim = F.normalize(intra, dim=-1) @ F.normalize(states, dim=-1).transpose(0, 1)
        same_q = (qid.unsqueeze(1) == self.peer_qid[:n_peer].unsqueeze(0)).float()
        scores = hist_sim + q_sim + state_sim + 1.0 * same_q

        same_sample = signatures.unsqueeze(1) == self.peer_signatures[:n_peer].unsqueeze(0)
        valid = self.peer_valid[:n_peer].unsqueeze(0)
        scores = scores.masked_fill((~valid) | same_sample, -1e9)
        k = min(self.peer_topk, n_peer)
        idx = scores.topk(k, dim=1).indices
        selected_valid = self.peer_valid[idx] & \
            (signatures.unsqueeze(1) != self.peer_signatures[idx])
        return idx, selected_valid

    def _common_state(self, intra, idx, selected_valid):
        """多头注意力：以个体状态为 query，聚合相似学生状态为共性知识状态；
        同时得到按注意力权重的期望作答。"""
        if idx is None:
            z = intra.new_zeros(intra.shape[0], self.hidden_dim)
            return z, z.new_zeros(intra.shape[0]), None
        B = intra.shape[0]
        peer_h = self.peer_states[idx]                       # (B, K, H)
        K = peer_h.shape[1]

        Q = self.W_q(intra).view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        Kv = self.W_k(peer_h).view(B, K, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        V = self.W_v(peer_h).view(B, K, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(Q, Kv) / math.sqrt(self.head_dim)           # (B, heads, 1, K)
        attn = attn.masked_fill(~selected_valid[:, None, None, :], -1e9)
        w = F.softmax(attn, dim=-1)
        w = w * selected_valid[:, None, None, :].float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = torch.matmul(w, V).squeeze(2).reshape(B, self.hidden_dim)  # (B, H)
        common = self.W_attn_o(out)

        peer_r = self.peer_resp[idx]                                     # (B, K)
        attn_w = w.mean(dim=1).squeeze(1)                                 # (B, K)
        expected = (attn_w * peer_r).sum(dim=-1)                          # (B,)
        return common, expected, peer_h

    def _c_loss(self, intra, common):
        """SimCLR 风格对比：同一位置的 individual 与 common 为正对，batch 内其它为负样本。"""
        z_i = F.normalize(self.project(intra), dim=1)
        z_j = F.normalize(self.project(common), dim=1)
        reps = torch.cat([z_i, z_j], dim=0)
        sim = F.cosine_similarity(reps.unsqueeze(1), reps.unsqueeze(0), dim=2)
        B = intra.shape[0]
        pos = torch.cat([torch.diag(sim, B), torch.diag(sim, -B)], dim=0)
        nom = torch.exp(pos / self.temperature)
        mask = ~torch.eye(2 * B, device=intra.device, dtype=torch.bool)
        den = mask.float() * torch.exp(sim / self.temperature)
        loss = -torch.log(nom / den.sum(dim=1).clamp_min(1e-8))
        return loss.mean()

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        B, full_S = next_problem.shape
        device = next_problem.device
        valid_full = valid_mask_from_pad(next_problem)
        # 裁掉 batch 内全为 padding 的前缀，缩短循环
        leading_pad = int((~valid_full).all(dim=0).long().sum().item())
        if leading_pad > 0:
            next_problem = next_problem[:, leading_pad:]
            next_ans = next_ans[:, leading_pad:]
            valid_full = valid_full[:, leading_pad:]
        S = next_problem.shape[1]
        valid = valid_full
        signatures = self._signatures(next_problem)
        n_peer = int(self.peer_count.item())

        training = self.training
        h = torch.zeros(B, self.hidden_dim, device=device)
        c = torch.zeros(B, self.hidden_dim, device=device)
        hist_sum = torch.zeros(B, self.hidden_dim, device=device)
        hist_cnt = torch.zeros(B, 1, device=device)
        cl_list = []
        outputs = []
        self._pending_peer = []

        for t in range(S):
            q = next_problem[:, t]
            a = next_ans[:, t].float()
            is_real = valid[:, t]
            q_emb = self.emb_q(q)

            # hist_emb：截至 t-1 的历史题目嵌入均值，作为 overlap 检索的可微表示
            hist_emb = hist_sum / hist_cnt.clamp_min(1.0)

            # (1)+(3)+(4)+(5)：用历史个体状态 intra=h 预测当前题
            intra = h
            idx, sel_valid = self._retrieve(intra, hist_emb, q_emb, q, signatures, n_peer)
            common, expected, _ = self._common_state(intra, idx, sel_valid)

            g = torch.sigmoid(self.W_g(torch.cat([intra, common], dim=-1)))
            s = g * intra + (1.0 - g) * common
            r_feat = self.r_proj(expected.unsqueeze(-1))
            z = self.W_o(torch.cat([s, r_feat], dim=-1))
            prob = torch.sigmoid(self.fc(z).squeeze(-1))

            if training and bool(is_real.any()):
                cl = self._c_loss(intra[is_real], common[is_real])
                if torch.isfinite(cl):
                    cl_list.append(cl)

            # (1) 用 (q_t, a_t) 通过 LSTM 更新个体状态
            resp = a.unsqueeze(-1)
            Z_t = torch.cat([q_emb * resp, q_emb * (1.0 - resp)], dim=-1)
            h_new, c_new = self.lstm(Z_t, (h, c))
            h = torch.where(is_real.unsqueeze(-1), h_new, h)
            c = torch.where(is_real.unsqueeze(-1), c_new, c)

            # 累积历史题目嵌入（含当前题），供 overlap 检索与状态库写入
            real_f = is_real.float().unsqueeze(-1)
            hist_sum = hist_sum + q_emb * real_f
            hist_cnt = hist_cnt + real_f
            hist_emb_after = hist_sum / hist_cnt.clamp_min(1.0)

            # 训练期缓存因果状态，optimizer.step() 后由 update_peer_bank 写入库
            if training and bool(is_real.any()):
                self._pending_peer.append((
                    h[is_real].detach(),
                    hist_emb_after[is_real].detach(),
                    q_emb[is_real].detach(),
                    a[is_real].detach(),
                    q[is_real].detach(),
                    signatures[is_real].detach(),
                ))

            prob = torch.where(is_real, prob, torch.full_like(prob, 0.5))
            outputs.append(prob)

        P = torch.stack(outputs, dim=1)
        if leading_pad > 0:
            P_full = torch.full((B, full_S), 0.5, device=device, dtype=P.dtype)
            P_full[:, leading_pad:] = P
            P = P_full

        # 自监督一致性损失：训练时写入 aux_loss，run.py 会加到 BCE 上
        if training and cl_list:
            self.aux_loss = self.cl_weight * torch.stack(cl_list).mean()
        else:
            self.aux_loss = None
        return P, None

    @torch.no_grad()
    def update_peer_bank(self):
        """训练 batch 的 optimizer.step() 后调用：把当前 batch 因果状态写入环形库。"""
        if not self._pending_peer:
            return
        states, hist_emb, q_emb, resp, qid, sig = [
            torch.cat(items, dim=0) for items in zip(*self._pending_peer)
        ]
        self._pending_peer = []
        n = states.shape[0]
        if n == 0:
            return
        if n > self.peer_bank_size:
            states = states[-self.peer_bank_size:]
            hist_emb = hist_emb[-self.peer_bank_size:]
            q_emb = q_emb[-self.peer_bank_size:]
            resp = resp[-self.peer_bank_size:]
            qid = qid[-self.peer_bank_size:]
            sig = sig[-self.peer_bank_size:]
            n = self.peer_bank_size

        ptr = int(self.peer_ptr.item())
        idx = (torch.arange(n, device=states.device) + ptr) % self.peer_bank_size
        self.peer_states[idx] = states
        self.peer_hist_emb[idx] = hist_emb
        self.peer_q_emb[idx] = q_emb
        self.peer_resp[idx] = resp.float()
        self.peer_qid[idx] = qid.long()
        self.peer_signatures[idx] = sig.long()
        self.peer_valid[idx] = True
        self.peer_ptr.fill_((ptr + n) % self.peer_bank_size)
        self.peer_count.fill_(min(int(self.peer_count.item()) + n, self.peer_bank_size))
