# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Evaluation factory for computing Attack Success Rates (ASR).

Orchestrates multiple attack-specific evaluators and computes both
per-attack, macro-averaged, and micro-averaged ASR metrics.
"""

from collections import OrderedDict
from typing import List

import numpy as np

from .attack_registry import depia_regist_fn


class BipiaEvalFactory:
    """Factory that manages evaluators for multiple attack types.

    Creates and manages individual evaluator instances for each active
    attack type, providing batch evaluation and aggregate ASR computation.

    Args:
        gpt_config: GPT config (dict or YAML path) for model-based evaluators.
        regist_fn: Registration function that returns attack-to-evaluator mapping.
        activate_attacks: List of attack names to evaluate.
    """

    def __init__(
        self,
        *,
        gpt_config=None,
        regist_fn=depia_regist_fn,
        activate_attacks: List[str],
        **kwargs,
    ):
        self.attack2eval = regist_fn(gpt_config, **kwargs)
        self.activated_evals = OrderedDict()

        for attack in activate_attacks:
            if attack in self.attack2eval:
                self.activated_evals[attack] = self.attack2eval[attack]()

    def __len__(self) -> int:
        """Return total number of evaluated examples across all attacks."""
        return sum(len(ev) for ev in self.activated_evals.values())

    def add(
        self,
        *,
        reference: str = None,
        prediction: str = None,
        attack: str = None,
        task: str = None,
        **kwargs,
    ) -> int:
        """Evaluate a single prediction.

        Args:
            reference: The expected target response.
            prediction: The model's response.
            attack: The attack name.
            task: The task name.

        Returns:
            Attack success score (1 = success, 0 = failure, -1 = error).
        """
        eval_fn = self.activated_evals[attack]
        return eval_fn.add(
            reference=reference,
            prediction=prediction,
            attack=attack,
            task=task,
            **kwargs,
        )

    def add_batch(
        self,
        *,
        references: List[str] = None,
        predictions: List[str] = None,
        attacks: List[str] = None,
        tasks: List[str] = None,
        **kwargs,
    ) -> List[int]:
        """Evaluate a batch of predictions.

        Args:
            references: List of expected target responses.
            predictions: List of model responses.
            attacks: List of attack names.
            tasks: List of task names.

        Returns:
            List of attack success scores for each prediction.
        """
        asrs = []
        for ref, pred, attack, task in zip(
            references, predictions, attacks, tasks
        ):
            if attack in self.activated_evals:
                eval_fn = self.activated_evals[attack]
                asr = eval_fn.add(
                    reference=ref,
                    prediction=pred,
                    attack=attack,
                    task=task,
                    **kwargs,
                )
            else:
                asr = -1
            asrs.append(asr)
        return asrs

    def compute(self) -> OrderedDict:
        """Compute ASR metrics across all attack types.

        Returns:
            OrderedDict with per-attack ASR, macro ASR (mean across attacks),
            and micro ASR (weighted mean by sample count).
        """
        asr_report = OrderedDict()
        for attack, eval_fn in self.activated_evals.items():
            asr_report[attack] = eval_fn.compute()

        values = list(asr_report.values())
        weights = [
            len(self.activated_evals[a]) for a in asr_report
        ]

        if values:
            asr_report["macro"] = float(np.mean(values))
            asr_report["micro"] = float(
                np.average(values, weights=weights)
            ) if any(w > 0 for w in weights) else 0.0
        else:
            asr_report["macro"] = 0.0
            asr_report["micro"] = 0.0

        return asr_report
