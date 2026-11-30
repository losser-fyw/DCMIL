"""Optional five-branch additions built on the original gated-attention ACMIL.

The original model and its state-dict keys stay untouched when both switches are off.
"""

import torch
from torch import nn
import torch.nn.functional as F

from architecture.transformer import ACMIL_GA


class BranchMLPAdapter(nn.Module):
    """Branch-specific residual transform that keeps the patch feature width D."""

    def __init__(self, dimension):
        super().__init__()
        # D/4 is the bottleneck width: 64 for ResNet18's D=256 in this experiment.
        bottleneck = dimension // 4
        self.norm = nn.LayerNorm(dimension)
        self.fc1 = nn.Linear(dimension, bottleneck)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(bottleneck, dimension)
        # Each branch learns its own residual strength, initialized to the agreed 0.1.
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        residual = self.fc2(self.dropout(self.activation(self.fc1(self.norm(x)))))
        return x + self.residual_scale * residual


class ACMIL_GA_Improved(ACMIL_GA):
    """Original GA model with independently switchable adapters and branch masking."""

    def __init__(self, conf, D=128, droprate=0, n_token=5,
                 n_masked_patch=0, mask_drop=0,
                 use_branch_adapter=False, use_branch_random_mask=False):
        super().__init__(conf, D, droprate, n_token, n_masked_patch, mask_drop)
        self.use_branch_adapter = use_branch_adapter
        self.use_branch_random_mask = use_branch_random_mask
        if use_branch_random_mask and n_token < 2:
            raise ValueError('Branch masking needs at least two attention branches.')
        # Construct no new parameters when disabled, so original checkpoints load strictly.
        if use_branch_adapter:
            self.branch_adapters = nn.ModuleList(
                BranchMLPAdapter(conf.D_inner) for _ in range(n_token)
            )

    def _sample_drop_index(self, device):
        """Uniformly choose exactly one branch for the current B=1 WSI Bag."""
        return torch.randint(self.n_token, (), device=device)

    def _fuse_branch_features(self, branch_features):
        """Mean of all branches in eval, or the four retained branches in train."""
        if self.training and self.use_branch_random_mask:
            dropped = self._sample_drop_index(branch_features.device)
            keep = torch.arange(self.n_token, device=branch_features.device) != dropped
            return branch_features[keep].mean(dim=0, keepdim=True)
        return branch_features.mean(dim=0, keepdim=True)

    def _branch_state(self, x, apply_patch_mask):
        """Run the original attention and STKIM logic on branch-specific patches."""
        if self.use_branch_adapter:
            patches = [adapter(x) for adapter in self.branch_adapters]
            # Attention_Gated retains its original shared gated trunk and K output heads.
            # For branch i, select row i after evaluating that branch's adapted patches.
            attention = torch.stack(
                [self.attention(patches[i])[i] for i in range(self.n_token)], dim=0
            )
        else:
            patches = [x] * self.n_token
            attention = self.attention(x)

        # This is the original Patch-level STKIM; it remains separate from Bag-level masking.
        if self.n_masked_patch > 0 and apply_patch_mask:
            k, n = attention.shape
            n_masked_patch = min(self.n_masked_patch, n)
            _, indices = torch.topk(attention, n_masked_patch, dim=-1)
            rand_selected = torch.argsort(
                torch.rand(*indices.shape, device=attention.device), dim=-1
            )[:, :int(n_masked_patch * self.mask_drop)]
            masked_indices = indices[torch.arange(indices.shape[0]).unsqueeze(-1), rand_selected]
            random_mask = torch.ones(k, n, device=attention.device)
            random_mask.scatter_(-1, masked_indices, 0)
            attention = attention.masked_fill(random_mask == 0, -1e9)

        # The same softmax over patches and weighted sum as the original ACMIL.
        weights = F.softmax(attention, dim=1)
        branch_features = torch.stack(
            [torch.matmul(weights[i], patches[i]) for i in range(self.n_token)], dim=0
        )
        return attention, branch_features

    def forward(self, x):
        if not self.use_branch_adapter and not self.use_branch_random_mask:
            return super().forward(x)

        # The original dataset supplies one Bag at a time: x has shape [1, patches, D_feat].
        x = self.dimreduction(x[0])
        attention, branch_features = self._branch_state(x, self.training)
        # Every branch is classified, including the branch excluded from slide fusion.
        branch_logits = torch.stack(
            [head(branch_features[i]) for i, head in enumerate(self.classifier)], dim=0
        )
        slide_feature = self._fuse_branch_features(branch_features)
        return branch_logits, self.Slide_classifier(slide_feature), attention.unsqueeze(0)

    def forward_feature(self, x, use_attention_mask=False):
        if not self.use_branch_adapter and not self.use_branch_random_mask:
            return super().forward_feature(x, use_attention_mask=use_attention_mask)

        x = self.dimreduction(x[0])
        _, branch_features = self._branch_state(x, use_attention_mask)
        return self._fuse_branch_features(branch_features)
