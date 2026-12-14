import torch
import torch.nn as nn

class PaperRealismLoss(nn.Module):
    """
    Makale Denklem: L = L_MAE + alpha * L_PLCC + beta * L_rank
    alpha = 0.5, beta = 1.0
    """
    def __init__(self, alpha=0.5, beta=1.0, eps=1e-8):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.l1 = nn.L1Loss()

    def plcc_loss(self, pred, target):
        pred_diff = pred - pred.mean()
        target_diff = target - target.mean()
        cov = (pred_diff * target_diff).sum()
        denom = torch.sqrt((pred_diff ** 2).sum() * (target_diff ** 2).sum() + self.eps)
        return 1.0 - torch.abs(cov / denom)

    def pairwise_ranking_loss(self, pred, target):
        n = pred.size(0)
        if n < 2:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        q_diff = target.unsqueeze(1) - target.unsqueeze(0)
        q_hat_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
        margin = torch.abs(q_diff)
        e_ij = torch.where(q_diff >= 0, torch.ones_like(q_diff), -torch.ones_like(q_diff))
        loss_mat = torch.relu(margin - e_ij * q_hat_diff)
        eye_mask = 1.0 - torch.eye(n, device=pred.device, dtype=pred.dtype)
        return (loss_mat * eye_mask).sum() / (n * (n - 1) + self.eps)

    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        l_mae = self.l1(preds, targets)
        l_plcc = self.plcc_loss(preds, targets)
        l_rank = self.pairwise_ranking_loss(preds, targets)
        total = l_mae + self.alpha * l_plcc + self.beta * l_rank
        return total, {"mae": l_mae.item(), "plcc_loss": l_plcc.item(), "rank": l_rank.item()}
