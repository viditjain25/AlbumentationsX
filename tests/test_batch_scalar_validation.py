"""Regression tests for scalar argument validation across batch samplers."""

from __future__ import annotations

import pytest
import torch

import albumentations.batch as batch


def _fresh_rng(seed: int = 137) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize(
    ("sampler", "kwargs", "field"),
    [
        (batch.sample_flip, {"direction": "horizontal", "p": torch.tensor([[0.5]])}, "selected"),
        (batch.sample_d4, {"p": torch.tensor([[0.5]])}, "elements"),
        (batch.sample_brightness_contrast, {"p": torch.tensor([[0.5]])}, "brightness"),
        (batch.sample_erasing, {"height": 17, "width": 19, "p": torch.tensor([[0.5]])}, "boxes"),
        (batch.sample_random_resized_crop, {"height": 17, "width": 19, "p": torch.tensor([[0.5]])}, "boxes"),
        (batch.sample_coarse_dropout, {"height": 17, "width": 19, "p": torch.tensor([[[0.5]]])}, "boxes"),
        (batch.sample_mixup, {"alpha": torch.tensor([[0.5]])}, "lambdas"),
        (batch.sample_cutmix, {"alpha": torch.tensor([[0.5]]), "height": 17, "width": 19}, "lambdas"),
        (batch.sample_gamma, {"p": torch.tensor([[0.5]])}, "exponents"),
    ],
)
def test_non_scalar_probability_or_alpha_rejected_before_drawing(sampler, kwargs, field) -> None:
    rng = _fresh_rng()
    before = rng.get_state()
    with pytest.raises(ValueError):
        sampler(batch_size=4, device=torch.device("cpu"), generator=rng, **kwargs)
    assert torch.equal(before, rng.get_state())

    valid_kwargs = {
        k: (0.5 if isinstance(v, torch.Tensor) else v)
        for k, v in kwargs.items()
    }
    retried = sampler(batch_size=4, device=torch.device("cpu"), generator=rng, **valid_kwargs)
    expected = sampler(batch_size=4, device=torch.device("cpu"), generator=_fresh_rng(), **valid_kwargs)
    torch.testing.assert_close(getattr(retried, field), getattr(expected, field))


@pytest.mark.parametrize(
    ("sampler", "kwargs"),
    [
        (batch.sample_cutmix, {"alpha": 1.0, "height": torch.tensor([[17]]), "width": 19}),
        (batch.sample_erasing, {"height": 17, "width": 19, "scale": (torch.tensor([[0.02]]), 0.33)}),
        (batch.sample_random_resized_crop, {"height": 17, "width": 19, "scale": (torch.tensor([[0.02]]), 0.33)}),
        (batch.sample_coarse_dropout, {"height": 17, "width": 19, "num_holes": (torch.tensor([[1]]), 4)}),
        (batch.sample_brightness_contrast, {"brightness_range": (torch.tensor([[-0.2]]), 0.2)}),
    ],
)
def test_non_scalar_dimensions_and_bounds_rejected_before_drawing(sampler, kwargs) -> None:
    rng = _fresh_rng()
    before = rng.get_state()
    with pytest.raises(ValueError):
        sampler(batch_size=3, device=torch.device("cpu"), generator=rng, **kwargs)
    assert torch.equal(before, rng.get_state())


@pytest.mark.parametrize(
    ("sampler", "kwargs"),
    [
        (batch.sample_flip, {"direction": "horizontal"}),
        (batch.sample_d4, {}),
        (batch.sample_brightness_contrast, {}),
        (batch.sample_erasing, {"height": 17, "width": 19}),
        (batch.sample_random_resized_crop, {"height": 17, "width": 19}),
        (batch.sample_coarse_dropout, {"height": 17, "width": 19}),
        (batch.sample_mixup, {"alpha": 1.0}),
        (batch.sample_cutmix, {"alpha": 1.0, "height": 17, "width": 19}),
        (batch.sample_gamma, {}),
    ],
)
def test_bool_batch_size_rejected_before_drawing(sampler, kwargs) -> None:
    rng = _fresh_rng()
    before = rng.get_state()
    with pytest.raises(ValueError):
        sampler(batch_size=True, device=torch.device("cpu"), generator=rng, **kwargs)
    assert torch.equal(before, rng.get_state())


def test_zero_dimensional_probability_tensor_preserved() -> None:
    gamma_plan = batch.sample_gamma(batch_size=4, device=torch.device("cpu"), generator=_fresh_rng(), p=torch.tensor(0.5))
    flip_plan = batch.sample_flip(
        batch_size=4, direction="horizontal", device=torch.device("cpu"), generator=_fresh_rng(), p=torch.tensor(0.5)
    )
    assert gamma_plan.exponents.shape == (4,)
    assert flip_plan.selected.shape == (4,)
