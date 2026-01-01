import torch
import torch.nn as nn
import torch.nn.functional as F


def _double_center(dist):
    row_mean = dist.mean(dim=1, keepdim=True)
    col_mean = dist.mean(dim=0, keepdim=True)
    grand_mean = dist.mean()
    return dist - row_mean - col_mean + grand_mean


def conditional_distance_correlation(x, y, labels):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    x = x.float()
    y = y.float()
    labels = labels.to(x.device)
    n = x.shape[0]
    d_cov_sum = torch.tensor(0.0, device=x.device)
    d_var_x_sum = torch.tensor(0.0, device=x.device)
    d_var_y_sum = torch.tensor(0.0, device=x.device)
    has_valid_class = False

    for cls in torch.unique(labels):
        idx = labels == cls
        if idx.sum() < 2:
            continue
        has_valid_class = True
        x_cls = x[idx]
        y_cls = y[idx]
        dist_x = torch.cdist(x_cls, x_cls, p=2)
        dist_y = torch.cdist(y_cls, y_cls, p=2)
        A = _double_center(dist_x)
        B = _double_center(dist_y)
        d_cov_sum += (A * B).sum()
        d_var_x_sum += (A * A).sum()
        d_var_y_sum += (B * B).sum()

    if not has_valid_class:
        return torch.tensor(0.0, device=x.device)

    if d_var_x_sum <= 1e-12 or d_var_y_sum <= 1e-12:
        return torch.tensor(0.0, device=x.device)
    denom = torch.sqrt(d_var_x_sum * d_var_y_sum)
    d_cor_sq = d_cov_sum / denom
    return torch.sqrt(torch.clamp(d_cor_sq, min=0.0, max=1.0))


def conditional_distance_correlation_joint(x, y, labels, sensitive_labels):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    x = x.float()
    y = y.float()
    labels = labels.to(x.device)
    sensitive_labels = sensitive_labels.to(x.device)
    n = x.shape[0]
    d_cov_sum = torch.tensor(0.0, device=x.device)
    d_var_x_sum = torch.tensor(0.0, device=x.device)
    d_var_y_sum = torch.tensor(0.0, device=x.device)
    has_valid_group = False

    pairs = torch.stack([labels, sensitive_labels], dim=1)
    for pair in torch.unique(pairs, dim=0):
        idx = (labels == pair[0]) & (sensitive_labels == pair[1])
        if idx.sum() < 2:
            continue
        has_valid_group = True
        x_grp = x[idx]
        y_grp = y[idx]
        dist_x = torch.cdist(x_grp, x_grp, p=2)
        dist_y = torch.cdist(y_grp, y_grp, p=2)
        A = _double_center(dist_x)
        B = _double_center(dist_y)
        d_cov_sum += (A * B).sum()
        d_var_x_sum += (A * A).sum()
        d_var_y_sum += (B * B).sum()

    if not has_valid_group:
        return torch.tensor(0.0, device=x.device)

    if d_var_x_sum <= 1e-12 or d_var_y_sum <= 1e-12:
        return torch.tensor(0.0, device=x.device)
    denom = torch.sqrt(d_var_x_sum * d_var_y_sum)
    d_cor_sq = d_cov_sum / denom
    return torch.sqrt(torch.clamp(d_cor_sq, min=0.0, max=1.0))


def _rbf_kernel(x, sigma):
    if x.shape[0] < 2:
        return torch.zeros((x.shape[0], x.shape[0]), device=x.device)
    dist_sq = torch.cdist(x, x, p=2).pow(2)
    gamma = 1.0 / (2.0 * sigma ** 2)
    return torch.exp(-gamma * dist_sq)


def hsic(x, y, sigma=1.0):
    n = x.shape[0]
    if n < 2:
        return torch.tensor(0.0, device=x.device)
    K = _rbf_kernel(x, sigma)
    L = _rbf_kernel(y, sigma)
    H = torch.eye(n, device=x.device) - (1.0 / n) * torch.ones(
        (n, n), device=x.device
    )
    Kc = H @ K @ H
    Lc = H @ L @ H
    return torch.trace(Kc @ Lc) / ((n - 1) ** 2)


def conditional_hsic(x, y, labels, sigma=1.0):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    labels = labels.to(x.device)
    n = x.shape[0]
    hsic_sum = torch.tensor(0.0, device=x.device)
    has_valid_class = False
    for cls in torch.unique(labels):
        idx = labels == cls
        n_cls = int(idx.sum().item())
        if n_cls < 2:
            continue
        has_valid_class = True
        hsic_cls = hsic(x[idx], y[idx], sigma=sigma)
        weight = (n_cls / n) ** 2
        hsic_sum += weight * hsic_cls
    if not has_valid_class:
        return torch.tensor(0.0, device=x.device)
    return hsic_sum


def conditional_hsic_joint(x, y, labels, sensitive_labels, sigma=1.0):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    labels = labels.to(x.device)
    sensitive_labels = sensitive_labels.to(x.device)
    n = x.shape[0]
    hsic_sum = torch.tensor(0.0, device=x.device)
    has_valid_group = False
    pairs = torch.stack([labels, sensitive_labels], dim=1)
    for pair in torch.unique(pairs, dim=0):
        idx = (labels == pair[0]) & (sensitive_labels == pair[1])
        n_grp = int(idx.sum().item())
        if n_grp < 2:
            continue
        has_valid_group = True
        hsic_grp = hsic(x[idx], y[idx], sigma=sigma)
        weight = (n_grp / n) ** 2
        hsic_sum += weight * hsic_grp
    if not has_valid_group:
        return torch.tensor(0.0, device=x.device)
    return hsic_sum


class MINE(nn.Module):
    def __init__(self, x_dim, z_dim, hidden_dim=512):
        super().__init__()
        self._layers = nn.ModuleList(
            [
                nn.Linear(x_dim + z_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim)
            ]
        )
        self._out_layer = nn.Linear(hidden_dim, 1)
        self._initialize_weights()

    def _initialize_weights(self):
        for name, param in self._layers.named_parameters():
            if "weight" in name:
                nn.init.kaiming_normal_(param, nonlinearity="relu")
            elif "bias" in name:
                nn.init.zeros_(param)
        for name, param in self._out_layer.named_parameters():
            if "weight" in name:
                nn.init.kaiming_normal_(param, nonlinearity="linear")
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x, z):
        combined = torch.cat([x, z], dim=1)
        for layer in self._layers:
            combined = F.relu(layer(combined))
        return self._out_layer(combined)


def mine_loss(mine, x, z):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    t_joint = mine(x, z)
    z_perm = z[torch.randperm(z.size(0), device=z.device)]
    t_marginal = mine(x, z_perm)
    mi_est = torch.mean(t_joint) - torch.log(torch.mean(torch.exp(t_marginal)))
    return torch.abs(mi_est)


def conditional_mine_loss(mine, x, z, labels):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    labels = labels.to(x.device)
    n = x.shape[0]
    loss_sum = torch.tensor(0.0, device=x.device)
    has_valid_class = False
    for cls in torch.unique(labels):
        idx = labels == cls
        n_cls = int(idx.sum().item())
        if n_cls < 2:
            continue
        has_valid_class = True
        loss_cls = mine_loss(mine, x[idx], z[idx])
        weight = n_cls / n
        loss_sum += weight * loss_cls
    if not has_valid_class:
        return torch.tensor(0.0, device=x.device)
    return loss_sum


def conditional_mine_loss_joint(mine, x, z, labels, sensitive_labels):
    if x.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    labels = labels.to(x.device)
    sensitive_labels = sensitive_labels.to(x.device)
    n = x.shape[0]
    loss_sum = torch.tensor(0.0, device=x.device)
    has_valid_group = False
    pairs = torch.stack([labels, sensitive_labels], dim=1)
    for pair in torch.unique(pairs, dim=0):
        idx = (labels == pair[0]) & (sensitive_labels == pair[1])
        n_grp = int(idx.sum().item())
        if n_grp < 2:
            continue
        has_valid_group = True
        loss_grp = mine_loss(mine, x[idx], z[idx])
        weight = n_grp / n
        loss_sum += weight * loss_grp
    if not has_valid_group:
        return torch.tensor(0.0, device=x.device)
    return loss_sum
