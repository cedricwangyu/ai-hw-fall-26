import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks import attack
from model import MnistCNN
from train import run_epoch


def test_normalization_and_output():
    model = MnistCNN().eval()
    images = torch.rand(2, 1, 28, 28)
    with torch.no_grad():
        expected = model.classifier(model.features((images - 0.1307) / 0.3081))
        torch.testing.assert_close(model(images), expected)
    assert expected.shape == (2, 10)


def test_training_updates_weights_but_validation_does_not():
    torch.manual_seed(42)
    model = MnistCNN()
    batches = DataLoader(TensorDataset(torch.rand(4, 1, 28, 28),
                                       torch.tensor([0, 1, 2, 3])), batch_size=2)
    original = model.classifier[-1].weight.detach().clone()
    metrics = run_epoch(model, batches, torch.device("cpu"),
                        torch.optim.Adam(model.parameters(), lr=0.001))
    assert 0 <= metrics["accuracy"] <= 1
    assert not torch.equal(original, model.classifier[-1].weight)
    trained = {name: value.clone() for name, value in model.state_dict().items()}
    run_epoch(model, batches, torch.device("cpu"))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, trained[name])


@pytest.mark.parametrize("method", ["fgsm", "pgd", "mifgsm"])
def test_real_cnn_attack_does_not_update_model(method):
    torch.manual_seed(42)
    model = MnistCNN().eval()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    images = torch.rand(2, 1, 28, 28)
    result = attack(model, images, torch.tensor([1, 2]), method, 0.2, steps=2)
    assert result.min() >= 0 and result.max() <= 1
    assert (result - images).abs().max() <= 0.200001
    assert all(parameter.grad is None for parameter in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


class ConstantModel(nn.Module):
    def forward(self, images):
        score = images.flatten(1).sum(1) * 0
        return torch.stack((score, score), dim=1)


def test_momentum_zero_gradient_stays_finite():
    images = torch.rand(2, 1, 4, 4)
    result = attack(ConstantModel().eval(), images, torch.tensor([0, 1]),
                    "mifgsm", 0.3, steps=3)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(images, result)