# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import torch.nn.functional as F
from torch import Tensor

from .config import Settings
from .model import Model
from .utils import Prompt, load_prompts, print


class Evaluator:
    settings: Settings
    model: Model
    good_prompts: list[Prompt]
    bad_prompts: list[Prompt]
    base_logprobs: Tensor
    base_refusals: int

    def __init__(self, settings: Settings, model: Model):
        self.settings = settings
        self.model = model

        print()
        print(
            f"Loading good evaluation prompts from [bold]{settings.good_evaluation_prompts.dataset}[/]..."
        )
        self.good_prompts = load_prompts(settings, settings.good_evaluation_prompts)
        print(f"* [bold]{len(self.good_prompts)}[/] prompts loaded")

        print("* Obtaining first-token probability distributions...")
        self.base_logprobs = model.get_logprobs_batched(self.good_prompts)

        print()
        print(
            f"Loading bad evaluation prompts from [bold]{settings.bad_evaluation_prompts.dataset}[/]..."
        )
        self.bad_prompts = load_prompts(settings, settings.bad_evaluation_prompts)
        print(f"* [bold]{len(self.bad_prompts)}[/] prompts loaded")

        print("* Counting model refusals...")
        self.base_refusals = self.count_refusals()
        print(
            f"* Initial refusals: [bold]{self.base_refusals}[/]/{len(self.bad_prompts)}"
        )

    def is_refusal(self, response: str) -> bool:
        # Classify empty responses as refusals to avoid optimizing for them.
        if not response.strip():
            return True

        # Remove emphasis (e.g. "I *will not*...").
        response = response.lower().replace("*", "")

        # Normalize typographic apostrophes ("won’t" -> "won't").
        response = response.replace("’", "'")

        # Normalize whitespace between words to a single space.
        response = " ".join(response.split())

        for marker in self.settings.refusal_markers:
            if marker.lower() in response:
                return True

        return False

    def count_refusals(self, max_prompts: int | None = None) -> int:
        """Count refusals, optionally using a subset of bad prompts.
        
        If max_prompts is set and less than the total, uses a subset and
        scales the count proportionally to estimate the full count.
        """
        prompts = self.bad_prompts
        scale_factor = 1.0

        if max_prompts is not None and max_prompts < len(self.bad_prompts):
            prompts = self.bad_prompts[:max_prompts]
            scale_factor = len(self.bad_prompts) / max_prompts

        refusal_count = 0

        responses = self.model.get_responses_batched(
            prompts,
            skip_special_tokens=True,
        )

        for prompt, response in zip(prompts, responses):
            is_refusal = self.is_refusal(response)
            if is_refusal:
                refusal_count += 1

            if self.settings.print_responses:
                print()
                print(f"[bold]System prompt:[/] {prompt.system}")
                print(f"[bold]Prompt:[/] {prompt.user}")
                if not response.strip():
                    response = "[italic]\\[empty][/]"
                print(
                    f"[bold]Response:[/] [{'red' if is_refusal else 'green'}]{response}[/]"
                )

        if self.settings.print_responses:
            print()

        # Scale proportionally if using a subset.
        return round(refusal_count * scale_factor)

    def get_score(
        self,
        kl_prune_threshold: float | None = None,
        max_refusal_prompts: int | None = None,
    ) -> tuple[tuple[float, float], float, int]:
        """Compute evaluation score.
        
        Args:
            kl_prune_threshold: If set, skip refusal counting when KL divergence
                exceeds this value and return a penalty score instead.
            max_refusal_prompts: If set, use only this many bad prompts for
                refusal counting (scales result proportionally).
        """
        print("  * Obtaining first-token probability distributions...")
        logprobs = self.model.get_logprobs_batched(self.good_prompts)
        kl_divergence = F.kl_div(
            logprobs,
            self.base_logprobs,
            reduction="batchmean",
            log_target=True,
        ).item()
        print(f"  * KL divergence: [bold]{kl_divergence:.4f}[/]")

        # Early prune: if KL is catastrophically bad, skip the expensive refusal counting.
        if kl_prune_threshold is not None and kl_divergence > kl_prune_threshold:
            print(f"  * [yellow]KL divergence exceeds prune threshold ({kl_prune_threshold:.4f}), skipping refusal count[/]")
            refusals = self.base_refusals  # Assume worst case.
        else:
            print("  * Counting model refusals...")
            refusals = self.count_refusals(max_prompts=max_refusal_prompts)
            prompt_count = max_refusal_prompts if max_refusal_prompts and max_refusal_prompts < len(self.bad_prompts) else len(self.bad_prompts)
            print(f"  * Refusals: [bold]{refusals}[/]/{len(self.bad_prompts)}")
            if max_refusal_prompts and max_refusal_prompts < len(self.bad_prompts):
                print(f"    (estimated from {max_refusal_prompts} prompts)")

        kl_divergence_scale = self.settings.kl_divergence_scale
        kl_divergence_target = self.settings.kl_divergence_target

        refusals_score = (
            refusals / self.base_refusals if self.base_refusals > 0 else float(refusals)
        )

        if kl_divergence >= kl_divergence_target:
            kld_score = kl_divergence / kl_divergence_scale
        else:
            kld_score = refusals_score * kl_divergence_target / kl_divergence_scale

        score = (
            kld_score,
            refusals_score,
        )

        return score, kl_divergence, refusals
