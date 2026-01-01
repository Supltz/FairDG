import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import AutoModel
import timm

# =====================================================
# CONDITIONAL NORMALIZATION (FiLM-style)
# =====================================================
class LambdaConditioner(nn.Module):
    def __init__(self, embed_dim=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def encode(self, lambda_val, batch_size, device):
        if lambda_val is None:
            lam = torch.zeros(batch_size, 1, device=device)
        elif torch.is_tensor(lambda_val):
            lam = lambda_val.to(device, dtype=torch.float32)
            if lam.dim() == 0:
                lam = lam.view(1, 1).expand(batch_size, 1)
            elif lam.dim() == 1:
                if lam.numel() == 1:
                    lam = lam.view(1, 1).expand(batch_size, 1)
                elif lam.numel() == batch_size:
                    lam = lam.view(batch_size, 1)
                else:
                    raise ValueError("lambda batch size mismatch.")
        else:
            lam = torch.tensor(lambda_val, device=device, dtype=torch.float32)
            lam = lam.view(1, 1).expand(batch_size, 1)
        lam = lam.clamp(0.0, 1.0)
        return self.mlp(lam)


class ConditionalBatchNorm2d(nn.Module):
    def __init__(self, bn, embed_dim):
        super().__init__()
        self.num_features = bn.num_features
        self.bn = nn.BatchNorm2d(
            bn.num_features,
            eps=bn.eps,
            momentum=bn.momentum,
            affine=False,
            track_running_stats=bn.track_running_stats
        )
        if bn.track_running_stats:
            self.bn.running_mean.data.copy_(bn.running_mean.data)
            self.bn.running_var.data.copy_(bn.running_var.data)
            self.bn.num_batches_tracked.data.copy_(bn.num_batches_tracked.data)
        if bn.affine:
            self.base_weight = nn.Parameter(bn.weight.data.clone())
            self.base_bias = nn.Parameter(bn.bias.data.clone())
        else:
            self.base_weight = nn.Parameter(torch.ones(bn.num_features))
            self.base_bias = nn.Parameter(torch.zeros(bn.num_features))
        self.to_scale_shift = nn.Linear(embed_dim, 2 * bn.num_features)
        self.current_cond = None

    def set_condition(self, cond):
        self.current_cond = cond

    def forward(self, x):
        normalized = self.bn(x)
        if self.current_cond is None:
            gamma = self.base_weight.view(1, -1, 1, 1)
            beta = self.base_bias.view(1, -1, 1, 1)
            return normalized * gamma + beta
        delta = self.to_scale_shift(self.current_cond)
        delta_gamma, delta_beta = delta.chunk(2, dim=-1)
        gamma = self.base_weight.unsqueeze(0) + delta_gamma
        beta = self.base_bias.unsqueeze(0) + delta_beta
        return normalized * gamma.view(-1, self.num_features, 1, 1) + beta.view(
            -1, self.num_features, 1, 1
        )


class ConditionalLayerNorm(nn.Module):
    def __init__(self, ln, embed_dim):
        super().__init__()
        if isinstance(ln.normalized_shape, int):
            self.normalized_shape = (ln.normalized_shape,)
        else:
            self.normalized_shape = tuple(ln.normalized_shape)
        self.hidden_size = self.normalized_shape[-1]
        self.eps = ln.eps
        if ln.elementwise_affine:
            self.base_weight = nn.Parameter(ln.weight.data.clone())
            self.base_bias = nn.Parameter(ln.bias.data.clone())
        else:
            self.base_weight = nn.Parameter(torch.ones(self.hidden_size))
            self.base_bias = nn.Parameter(torch.zeros(self.hidden_size))
        self.to_scale_shift = nn.Linear(embed_dim, 2 * self.hidden_size)
        self.current_cond = None

    def set_condition(self, cond):
        self.current_cond = cond

    def forward(self, x):
        normalized = F.layer_norm(
            x, self.normalized_shape, None, None, self.eps
        )
        if x.dim() < 2:
            return normalized
        if x.dim() == 2:
            base_shape = (1, self.hidden_size)
            cond_shape = (x.size(0), self.hidden_size)
        else:
            base_shape = (1,) + (1,) * (x.dim() - 2) + (self.hidden_size,)
            cond_shape = (x.size(0),) + (1,) * (x.dim() - 2) + (self.hidden_size,)
        if self.current_cond is None:
            gamma = self.base_weight.view(*base_shape)
            beta = self.base_bias.view(*base_shape)
            return normalized * gamma + beta
        delta = self.to_scale_shift(self.current_cond)
        delta_gamma, delta_beta = delta.chunk(2, dim=-1)
        gamma = self.base_weight.unsqueeze(0) + delta_gamma
        beta = self.base_bias.unsqueeze(0) + delta_beta
        return normalized * gamma.view(*cond_shape) + beta.view(*cond_shape)


def set_condition(model, cond):
    for module in model.modules():
        if hasattr(module, "set_condition"):
            module.set_condition(cond)


def replace_batchnorms(module, embed_dim):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, ConditionalBatchNorm2d(child, embed_dim))
        else:
            replace_batchnorms(child, embed_dim)


def replace_layernorms(module, embed_dim):
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, ConditionalLayerNorm(child, embed_dim))
        else:
            replace_layernorms(child, embed_dim)


# =====================================================
# CELEBA – RESNET18
# =====================================================
def build_resnet18(num_classes=3):
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# =====================================================
# AFFECTNET – SWIN BASE
# =====================================================
def build_swin_base(num_classes=7):
    model = timm.create_model(
        "swin_base_patch4_window7_224",
        pretrained=True,
        num_classes=num_classes
    )
    return model


# =====================================================
# JIGSAW – SENTENCE BERT
# =====================================================
class SentenceBERTClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.classifier = nn.Linear(
            self.encoder.config.hidden_size, num_classes
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(pooled)


class ConditionalResNet18(nn.Module):
    def __init__(self, num_classes=3, lambda_embed_dim=16):
        super().__init__()
        self.base = build_resnet18(num_classes)
        self.lambda_conditioner = LambdaConditioner(lambda_embed_dim)
        for layer_name in ("layer3", "layer4"):
            replace_batchnorms(getattr(self.base, layer_name), lambda_embed_dim)

    def forward(self, x, lambda_val=None):
        cond = self.lambda_conditioner.encode(
            lambda_val, x.size(0), x.device
        )
        set_condition(self.base, cond)
        return self.base(x)


class ConditionalSwinBase(nn.Module):
    def __init__(self, num_classes=7, lambda_embed_dim=16):
        super().__init__()
        self.base = build_swin_base(num_classes)
        self.lambda_conditioner = LambdaConditioner(lambda_embed_dim)
        if hasattr(self.base, "layers") and self.base.layers:
            last_stage = self.base.layers[-1]
            for block in last_stage.blocks:
                replace_layernorms(block, lambda_embed_dim)

    def forward(self, x, lambda_val=None):
        cond = self.lambda_conditioner.encode(
            lambda_val, x.size(0), x.device
        )
        set_condition(self.base, cond)
        return self.base(x)


class ConditionalSentenceBERTClassifier(nn.Module):
    def __init__(self, num_classes=3, lambda_embed_dim=16, last_n_layers=2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.classifier = nn.Linear(
            self.encoder.config.hidden_size, num_classes
        )
        self.lambda_conditioner = LambdaConditioner(lambda_embed_dim)
        encoder_layers = getattr(self.encoder, "encoder", None)
        if encoder_layers is not None and hasattr(encoder_layers, "layer"):
            layers = encoder_layers.layer
            start = max(0, len(layers) - last_n_layers)
            for layer in layers[start:]:
                replace_layernorms(layer, lambda_embed_dim)

    def forward(self, input_ids, attention_mask, lambda_val=None):
        cond = self.lambda_conditioner.encode(
            lambda_val, input_ids.size(0), input_ids.device
        )
        set_condition(self.encoder, cond)
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(pooled)
