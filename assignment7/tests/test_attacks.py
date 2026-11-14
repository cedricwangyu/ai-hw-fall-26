import pytest
import torch
from torch import nn

from attacks import attack, attack_metrics


class ToyModel(nn.Module):
    def forward(self, images):
        score = images.flatten(1).mean(1)
        return torch.stack((score, -score), dim=1)


@pytest.mark.parametrize("method", ["fgsm", "pgd", "mifgsm"])
def test_bounds_direction_and_parameter_gradients(method):
    model = ToyModel().eval()
    images = torch.full((3, 1, 4, 4), 0.5)
    labels = torch.zeros(3, dtype=torch.long)
    result = attack(model, images, labels, method, 0.2, steps=5,
                    random_start=False)
    assert result.min() >= 0 and result.max() <= 1
    assert (result - images).abs().max() <= 0.200001
    assert torch.all(result < images)
    assert not result.requires_grad
    assert torch.equal(images, torch.full_like(images, 0.5))


@pytest.mark.parametrize("method", ["fgsm", "pgd", "mifgsm"])
def test_zero_budget_is_identity(method):
    images = torch.rand(3, 1, 4, 4)
    assert torch.equal(attack(ToyModel().eval(), images, torch.zeros(
        3, dtype=torch.long), method, 0), images)


def test_fgsm_matches_closed_form():
    images = torch.tensor([[[[0.05, 0.5], [0.95, 1.0]]]])
    result = attack(ToyModel().eval(), images, torch.tensor([0]), "fgsm", 0.2)
    torch.testing.assert_close(result, (images - 0.2).clamp(0, 1))


def test_asr_excludes_original_mistakes():
    metrics = attack_metrics(torch.tensor([0, 1, 0, 0]),
                             torch.tensor([1, 1, 1, 0]),
                             torch.tensor([0, 1, 1, 1]))
    assert metrics["clean_correct"] == 2
    assert metrics["successful_attacks"] == 1
    assert metrics["attack_success_rate"] == 0.5
    assert metrics["adversarial_accuracy"] == 0.5


def test_no_eligible_samples_has_undefined_asr():
    assert attack_metrics(torch.tensor([1]), torch.tensor([1]),
                          torch.tensor([0]))["attack_success_rate"] is None


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, float("nan")])
def test_invalid_budget(epsilon):
    with pytest.raises(ValueError):
        attack(ToyModel().eval(), torch.rand(1, 1, 4, 4),
               torch.tensor([0]), "fgsm", epsilon)