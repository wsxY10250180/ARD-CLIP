import torch
from torch.nn import functional as F


def compute_visual_score_with_abnormal_repulsion(
        scores_vis,
        query_patch_feats,  # [N, D]  当前查询图像的patch特征（L2归一化）
        anomaly_bank,  # [M, D]  异常记忆库所有特征（L2归一化）
        eps=1e-8,
        temperature=0.1,
        norm_pow=2
):
    dist_normal = scores_vis ** norm_pow

    dist_to_abn = torch.cdist(query_patch_feats, anomaly_bank)
    top_sims, top_indices = torch.topk(dist_to_abn, k=dist_to_abn.shape[-1], dim=-1, largest=False)
    logits = -top_sims / temperature
    weights = torch.softmax(logits, dim=-1)
    selected = anomaly_bank[top_indices]  # [N, K, D]
    agg_abn = torch.sum(weights.unsqueeze(-1) * selected, dim=1)  # [N, D]
    agg_abn = F.normalize(agg_abn, dim=-1)
    min_dist_abnormal = torch.norm(query_patch_feats - agg_abn, dim=-1) ** norm_pow

    scores_gate = dist_normal / (dist_normal + 0.5 * min_dist_abnormal + eps)
    return scores_gate  # [N]


def compute_text_score_with_visual_repulsion(
        f_query_batch,  # [N, D] 查询特征（L2归一化）
        anomaly_bank,  # [M, D] 异常记忆库
        agg_nor,  # [K, D] 正常记忆库
        temperature=0.1,
        eps=1e-8,
        alpha=0.2
):
    sims = torch.mm(f_query_batch, anomaly_bank.T)  # [N, M]
    top_sims, top_indices = torch.topk(sims, k=sims.shape[-1], dim=-1)
    weights = torch.softmax(top_sims / temperature, dim=-1)
    selected = anomaly_bank[top_indices]  # [N, K, D]
    agg_abn = torch.sum(weights.unsqueeze(-1) * selected, dim=1)  # [N, D]

    sim_abn = torch.cosine_similarity(f_query_batch, agg_abn, dim=-1)  # [N]
    sim_abn = torch.clamp(sim_abn, min=0.0)
    sim_nor = torch.cosine_similarity(f_query_batch, agg_nor, dim=-1)  # [N]
    sim_nor = torch.clamp(sim_nor, min=0.0)

    visual_ratio = sim_abn / (sim_abn + sim_nor + eps)  # [N]，范围 [0, 1]

    return (1 - alpha) + alpha * visual_ratio
