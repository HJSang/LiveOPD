"""Backend-neutral API for streaming training-side weights as HF-named tensors."""

import dataclasses
import itertools
import os
import zlib
from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from typing import ClassVar

import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import (
    AtomicUpdateGroup,
    assemble_atomic_update_groups,
    pack_units_by_size,
)


@dataclasses.dataclass(frozen=True)
class WeightUpdatePlacement:
    """Which training-side parallel dims the iterator gathers before yielding.

    A gathered dim: every yielded tensor is full along that dim on every rank
    of that dim's group. A non-gathered dim: each rank yields its own shard of
    the param set.
    """

    gather_pp: bool
    # Always gathered today; explicit so a future protocol can relax them.
    gather_tp: bool = True
    gather_ep: bool = True

    @property
    def is_full_gather(self) -> bool:
        return self.gather_pp and self.gather_tp and self.gather_ep


def resolve_placement(required: WeightUpdatePlacement, forced: WeightUpdatePlacement | None) -> WeightUpdatePlacement:
    """Join of the protocol's required placement and the iterator's forced one:
    a dim is gathered if either side gathers it."""
    if forced is None:
        return required
    return WeightUpdatePlacement(
        gather_pp=required.gather_pp or forced.gather_pp,
        gather_tp=required.gather_tp or forced.gather_tp,
        gather_ep=required.gather_ep or forced.gather_ep,
    )


def _with_fixed_weight_noise(units, std: float, relative: bool = False):
    """Synthetic train-inference mismatch (arXiv:2609.20807, Sec. 5.2): the rollout engines get theta + delta,
    delta ~ N(0, std^2) drawn once per HF tensor (seeded by its name), so the offset is the same at every sync.
    With relative=True the noise std is std * rms(tensor), so it scales with each tensor's magnitude.
    Only bf16/fp16/fp32 tensors are perturbed; do not combine with a quantized rollout (its scales are fp32)."""
    for unit in units:
        noisy = []
        for name, tensor in unit:
            if tensor.is_floating_point() and tensor.element_size() >= 2:
                gen = torch.Generator(device=tensor.device).manual_seed(zlib.crc32(name.encode()))
                delta = torch.randn(tensor.shape, generator=gen, device=tensor.device, dtype=torch.float32)
                scale = std * tensor.float().pow(2).mean().sqrt() if relative else std
                tensor = (tensor.float() + scale * delta).to(tensor.dtype)
            noisy.append((name, tensor))
        yield noisy


class HfWeightIteratorBase(ABC):
    """Streams a training model's weights as HF-named tensors.

    Collective: every training rank must drive the iterators in lockstep.
    Yielded tensors are freshly allocated per bucket and stay valid while the
    caller holds a reference.
    """

    # Placement this implementation can produce; None means any.
    forced_placement: ClassVar[WeightUpdatePlacement | None] = None

    def __init__(
        self,
        args: Namespace,
        model,
        *,
        placement: WeightUpdatePlacement,
        model_name: str,
        quantization_config: dict | None,
    ) -> None:
        self.args = args
        self.model = model
        self.placement = placement
        self.model_name = model_name
        self.quantization_config = quantization_config

    @classmethod
    def build(
        cls,
        args: Namespace,
        model,
        *,
        required_placement: WeightUpdatePlacement,
        model_name: str,
        quantization_config: dict | None,
    ) -> "HfWeightIteratorBase":
        return cls(
            args,
            model,
            placement=resolve_placement(required_placement, cls.forced_placement),
            model_name=model_name,
            quantization_config=quantization_config,
        )

    def iter_hf_weights(
        self,
        weights: Mapping[str, torch.Tensor] | None,
        *,
        include_base: bool = True,
        adapters: Sequence[tuple[str, object]] = (),
        materialize: bool = True,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Model weights as size-bounded buckets of HF-named GPU tensors;
        atomic update groups are never split across buckets.

        ``weights``: backend-native named weights to read; None reads the live
        model parameters. ``adapters``: ``(lora_name, adapter_or_None)`` pairs
        whose tensors join the stream under ``{lora_name}:{hf_key}`` names.
        ``materialize=False`` joins every collective but yields nothing.
        """

        def prefixed_units(lora_name, adapter):
            for unit in self._iter_hf_adapter_units(adapter, materialize=materialize):
                yield [(f"{lora_name}:{name}", tensor) for name, tensor in unit]

        hf_param_units = self._iter_hf_param_units(weights, materialize=materialize) if include_base else iter(())
        noise_std = float(os.environ.get("MILES_ROLLOUT_WEIGHT_NOISE_STD") or 0)
        if include_base and noise_std > 0:
            relative = os.environ.get("MILES_ROLLOUT_WEIGHT_NOISE_RELATIVE") == "1"
            hf_param_units = _with_fixed_weight_noise(hf_param_units, noise_std, relative)
        for lora_name, adapter in adapters:
            hf_param_units = itertools.chain(hf_param_units, prefixed_units(lora_name, adapter))
        atomic_update_groups = self._hf_atomic_update_groups() if include_base and materialize else []
        hf_param_units = assemble_atomic_update_groups(hf_param_units, atomic_update_groups)
        yield from pack_units_by_size(hf_param_units, self.args.update_weight_buffer_size)

    @abstractmethod
    def _iter_hf_param_units(
        self,
        weights: Mapping[str, torch.Tensor] | None,
        *,
        materialize: bool,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Backend hook: one unit per training-side parameter, holding every HF
        tensor it converted into (a weight, or weight + quant scales), honoring
        ``self.placement``. Collectives must run lockstep on every rank;
        ``materialize=False`` joins them but yields nothing."""

    def _hf_atomic_update_groups(self) -> list[AtomicUpdateGroup]:
        """Backend hook: HF-namespace atomic groups for this model. Default none."""
        return []

    def materialize_adapter(self, adapter, *, materialize: bool = True) -> dict[str, torch.Tensor]:
        """One adapter as ``{hf_key: tensor}``, skipping the transport bucketing.
        Collective: ``materialize=False`` joins the gathers, returns {}."""
        return {
            name: tensor
            for unit in self._iter_hf_adapter_units(adapter, materialize=materialize)
            for name, tensor in unit
        }

    @abstractmethod
    def _iter_hf_adapter_units(self, adapter, *, materialize: bool) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Backend hook: this rank's slice of the adapter per ``self.placement``,
        one unit per parameter, bare ``hf_key`` names, rank-trimmed. Collectives
        must run lockstep on every rank; ``materialize=False`` joins them but
        yields nothing."""
