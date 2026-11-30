"""Checks for the five-branch ACMIL additions without changing the training loop."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.transformer import ACMIL_GA
from architecture.acmil_ga_improved import ACMIL_GA_Improved


def make_model(adapter=False, branch_mask=False):
    # ResNet18 features are 512 wide; the original natural-supervised run uses D_inner=256.
    conf = SimpleNamespace(D_feat=512, D_inner=256, n_class=2, n_token=5)
    return ACMIL_GA_Improved(
        conf,
        n_token=5,
        n_masked_patch=10,
        mask_drop=0.6,
        use_branch_adapter=adapter,
        use_branch_random_mask=branch_mask,
    )


class ImprovedACMILTests(unittest.TestCase):
    def test_both_off_matches_original_and_loads_old_checkpoint_strictly(self):
        conf = SimpleNamespace(D_feat=512, D_inner=256, n_class=2, n_token=5)
        original = ACMIL_GA(conf, n_token=5, n_masked_patch=0, mask_drop=0.6)
        improved = make_model()
        improved.load_state_dict(original.state_dict(), strict=True)
        original.eval()
        improved.eval()
        x = torch.randn(1, 13, 512)
        for got, expected in zip(improved(x), original(x)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_five_adapters_have_independent_parameters_and_expected_width(self):
        model = make_model(adapter=True)
        self.assertEqual(len(model.branch_adapters), 5)
        self.assertEqual(model.branch_adapters[0].fc1.in_features, 256)
        self.assertEqual(model.branch_adapters[0].fc1.out_features, 64)
        self.assertEqual(len({a.fc1.weight.data_ptr() for a in model.branch_adapters}), 5)
        for adapter in model.branch_adapters:
            self.assertAlmostEqual(float(adapter.residual_scale.detach()), 0.1, places=6)
            self.assertTrue(adapter.residual_scale.requires_grad)

    def test_branch_mask_keeps_original_patch_mask_and_branch_outputs(self):
        conf = SimpleNamespace(D_feat=512, D_inner=256, n_class=2, n_token=5)
        original = ACMIL_GA(conf, n_token=5, n_masked_patch=10, mask_drop=0.6)
        improved = make_model(branch_mask=True)
        improved.load_state_dict(original.state_dict(), strict=True)
        original.train()
        improved.train()
        x = torch.randn(1, 13, 512)
        torch.manual_seed(123)
        original_branches, _, original_attention = original(x)
        torch.manual_seed(123)
        improved_branches, _, improved_attention = improved(x)
        torch.testing.assert_close(improved_attention, original_attention, rtol=0, atol=0)
        torch.testing.assert_close(improved_branches, original_branches, rtol=0, atol=0)

    def test_one_of_five_bag_features_is_omitted_only_during_training(self):
        model = make_model(branch_mask=True)
        model._sample_drop_index = lambda device: torch.tensor(4, device=device)
        features = torch.arange(5, dtype=torch.float32).view(5, 1).expand(5, 256)
        model.train()
        torch.testing.assert_close(model._fuse_branch_features(features),
                                   torch.full((1, 256), 1.5))
        model.eval()
        torch.testing.assert_close(model._fuse_branch_features(features),
                                   torch.full((1, 256), 2.0))

    def test_random_choice_is_balanced_and_masked_branch_keeps_aux_gradient(self):
        model = make_model(adapter=True, branch_mask=True)
        draws = torch.bincount(
            torch.stack([model._sample_drop_index(torch.device('cpu')) for _ in range(5000)]),
            minlength=5,
        ).float() / 5000
        self.assertTrue(torch.all(torch.abs(draws - 0.2) < 0.03))

        model._sample_drop_index = lambda device: torch.tensor(4, device=device)
        model.train()
        x = torch.randn(1, 13, 512)
        label = torch.tensor([1])
        branch_logits, slide_logits, attn = model(x)
        self.assertEqual(tuple(branch_logits.shape), (5, 2))
        self.assertEqual(tuple(slide_logits.shape), (1, 2))
        self.assertEqual(tuple(attn.shape), (1, 5, 13))
        branch_loss = nn.CrossEntropyLoss()(branch_logits, label.repeat_interleave(5))
        slide_loss = nn.CrossEntropyLoss()(slide_logits, label)
        attention = attn.softmax(dim=-1)
        diff_loss = sum(
            torch.cosine_similarity(attention[:, i], attention[:, j], dim=-1).mean() / 10
            for i in range(5) for j in range(i + 1, 5)
        )
        loss = branch_loss + slide_loss + diff_loss
        self.assertTrue(torch.isfinite(loss))
        masked_adapter = model.branch_adapters[4]
        slide_loss.backward(retain_graph=True)
        self.assertEqual(masked_adapter.fc1.weight.grad.abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        # The omitted branch still receives the original branch-supervision loss.
        branch_loss.backward(retain_graph=True)
        self.assertIsNotNone(masked_adapter.fc1.weight.grad)
        self.assertGreater(masked_adapter.fc1.weight.grad.abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(masked_adapter.fc1.weight.grad)
        self.assertGreater(masked_adapter.fc1.weight.grad.abs().sum().item(), 0)

    def test_all_four_ablation_settings_forward(self):
        x = torch.randn(1, 11, 512)
        for adapter in (False, True):
            for branch_mask in (False, True):
                model = make_model(adapter=adapter, branch_mask=branch_mask)
                model.eval()
                branch_logits, slide_logits, attn = model(x)
                self.assertEqual(tuple(branch_logits.shape), (5, 2))
                self.assertEqual(tuple(slide_logits.shape), (1, 2))
                self.assertEqual(tuple(attn.shape), (1, 5, 11))
                bag_feature = model.forward_feature(x)
                self.assertEqual(tuple(bag_feature.shape), (1, 256))
                torch.testing.assert_close(model.Slide_classifier(bag_feature), slide_logits)

    def test_medical_ssl_feature_width_forward_and_backward(self):
        # ViT-S/16 medical SSL features are 384 wide; the project reduces them to 128.
        conf = SimpleNamespace(D_feat=384, D_inner=128, n_class=2, n_token=5)
        model = ACMIL_GA_Improved(
            conf, n_token=5, n_masked_patch=10, mask_drop=0.6,
            use_branch_adapter=True, use_branch_random_mask=True,
        )
        self.assertEqual(model.branch_adapters[0].fc1.out_features, 32)
        model.train()
        branch_logits, slide_logits, attention = model(torch.randn(1, 17, 384))
        self.assertEqual(tuple(branch_logits.shape), (5, 2))
        self.assertEqual(tuple(slide_logits.shape), (1, 2))
        self.assertEqual(tuple(attention.shape), (1, 5, 17))
        loss = nn.CrossEntropyLoss()(branch_logits, torch.ones(5, dtype=torch.long))
        loss += nn.CrossEntropyLoss()(slide_logits, torch.ones(1, dtype=torch.long))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.branch_adapters[0].fc1.weight.grad.abs().sum().item(), 0)

    def test_bracs_three_class_output_and_loss(self):
        # BRACS maps seven source labels into three WSI classes; the model must
        # retain three logits per branch and for the fused slide prediction.
        for d_feat, d_inner in ((384, 128), (512, 256)):
            conf = SimpleNamespace(D_feat=d_feat, D_inner=d_inner,
                                   n_class=3, n_token=5)
            model = ACMIL_GA_Improved(
                conf, n_token=5, n_masked_patch=10, mask_drop=0.6,
                use_branch_adapter=True, use_branch_random_mask=True,
            )
            model.train()
            branch_logits, slide_logits, attention = model(torch.randn(1, 19, d_feat))
            self.assertEqual(tuple(branch_logits.shape), (5, 3))
            self.assertEqual(tuple(slide_logits.shape), (1, 3))
            self.assertEqual(tuple(attention.shape), (1, 5, 19))
            branch_loss = nn.CrossEntropyLoss()(branch_logits, torch.full((5,), 2))
            slide_loss = nn.CrossEntropyLoss()(slide_logits, torch.tensor([2]))
            normalized = attention.softmax(-1)
            difference = sum(
                torch.cosine_similarity(normalized[:, i], normalized[:, j], dim=-1).mean() / 10
                for i in range(5) for j in range(i + 1, 5)
            )
            total = branch_loss + slide_loss + difference
            self.assertTrue(torch.isfinite(total))
            total.backward()
            self.assertGreater(model.branch_adapters[0].fc1.weight.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
