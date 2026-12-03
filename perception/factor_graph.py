"""Experimental open-world joint grounding with explicit evidence dependencies."""

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np

from .contracts import UNKNOWN


def logsumexp(x, axis=None):
    x = np.asarray(x, float)
    maximum = np.max(x, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(maximum), maximum, 0)
    with np.errstate(divide="ignore"):
        value = safe + np.log(np.exp(x - safe).sum(axis=axis, keepdims=True))
    return (
        np.squeeze(value, axis=axis)
        if axis is not None
        else float(value.reshape(-1)[0])
    )


def normalize(log_values):
    normalizer = logsumexp(log_values)
    if not np.isfinite(normalizer):
        raise ValueError("Inconsistent graph: all states have zero support")
    return np.asarray(log_values, float) - normalizer


@dataclass(frozen=True)
class Variable:
    identifier: str
    candidates: tuple
    log_unary: tuple
    evidence_ids: frozenset = frozenset()

    def __post_init__(self):
        if (
            not self.identifier
            or UNKNOWN not in self.candidates
            or len(set(self.candidates)) != len(self.candidates)
        ):
            raise ValueError("Distinct candidates including UNKNOWN are required")
        if len(self.log_unary) != len(self.candidates):
            raise ValueError("Unary candidate count mismatch")
        values = np.asarray(self.log_unary, float)
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("Invalid unary potential")
        normalize(values)


@dataclass(frozen=True)
class Factor:
    identifier: str
    scope: tuple
    log_potential: np.ndarray
    evidence_ids: frozenset
    relation_type: str


class FactorGraph:
    def __init__(self, variables, factors=()):
        self.variables = {v.identifier: v for v in variables}
        if len(self.variables) != len(variables):
            raise ValueError("Duplicate variable")
        self.factors = tuple(factors)
        seen_factors = set()
        evidence = set()
        # Correlated observations belong in one joint factor, not several
        # independently multiplied unaries or a recycled relational conclusion.
        for variable in variables:
            if evidence.intersection(variable.evidence_ids):
                raise ValueError("Correlated unary evidence requires a joint factor")
            evidence.update(variable.evidence_ids)
        for factor in self.factors:
            if (
                factor.identifier in seen_factors
                or not factor.scope
                or len(set(factor.scope)) != len(factor.scope)
            ):
                raise ValueError("Invalid or repeated factor")
            seen_factors.add(factor.identifier)
            if any(v not in self.variables for v in factor.scope):
                raise ValueError("Unknown factor variable")
            shape = tuple(len(self.variables[v].candidates) for v in factor.scope)
            values = np.asarray(factor.log_potential, float)
            if (
                values.shape != shape
                or np.isnan(values).any()
                or np.isposinf(values).any()
            ):
                raise ValueError("Invalid factor table")
            if evidence.intersection(factor.evidence_ids):
                raise ValueError(
                    "Correlated evidence counted twice; combine its joint potential first"
                )
            evidence.update(factor.evidence_ids)

    def exact(self, maximum_states=1_000_000):
        names = list(self.variables)
        sizes = [len(v.candidates) for v in self.variables.values()]
        states = prod(sizes)
        if states > maximum_states:
            raise ValueError("Exact enumeration state budget exceeded")
        indices = {v: i for i, v in enumerate(names)}
        assignments = list(product(*(range(n) for n in sizes)))
        logp = np.empty(states)
        for i, assignment in enumerate(assignments):
            value = sum(
                self.variables[v].log_unary[assignment[j]] for j, v in enumerate(names)
            )
            for f in self.factors:
                value += f.log_potential[tuple(assignment[indices[v]] for v in f.scope)]
            logp[i] = value
        probabilities = np.exp(normalize(logp))
        marginals = {v: np.zeros(sizes[j]) for j, v in enumerate(names)}
        for assignment, p in zip(assignments, probabilities):
            for j, v in enumerate(names):
                marginals[v][assignment[j]] += p
        return dict(
            marginals=marginals,
            states=states,
            log_partition=logsumexp(logp),
            converged=True,
            residual=0.0,
            iterations=1,
        )

    def belief_propagation(self, damping=0.5, tolerance=1e-10, maximum_iterations=200):
        if not 0 <= damping < 1 or tolerance <= 0 or maximum_iterations < 1:
            raise ValueError("Invalid belief-propagation budget")
        neighbors = {v: [] for v in self.variables}
        messages = {}
        for i, factor in enumerate(self.factors):
            for v in factor.scope:
                neighbors[v].append(i)
                messages[i, v] = normalize(np.zeros(len(self.variables[v].candidates)))
        residual = 0.0
        for iteration in range(1, maximum_iterations + 1):
            updated = {}
            residual = 0.0
            for i, factor in enumerate(self.factors):
                for target in factor.scope:
                    table = np.array(factor.log_potential, float, copy=True)
                    for axis, v in enumerate(factor.scope):
                        if v == target:
                            continue
                        incoming = np.array(self.variables[v].log_unary, float)
                        for other in neighbors[v]:
                            if other != i:
                                incoming += messages[other, v]
                        shape = [1] * len(factor.scope)
                        shape[axis] = len(incoming)
                        table += normalize(incoming).reshape(shape)
                    axes = tuple(j for j, v in enumerate(factor.scope) if v != target)
                    proposal = normalize(logsumexp(table, axis=axes) if axes else table)
                    old = messages[i, target]
                    value = (
                        np.logaddexp(
                            np.log(damping) + old, np.log1p(-damping) + proposal
                        )
                        if damping
                        else proposal
                    )
                    value = normalize(value)
                    updated[i, target] = value
                    residual = max(
                        residual, float(np.max(abs(np.exp(value) - np.exp(old))))
                    )
            messages = updated
            if residual <= tolerance:
                break
        marginals = {}
        for v, variable in self.variables.items():
            value = np.array(variable.log_unary, float)
            for i in neighbors[v]:
                value += messages[i, v]
            marginals[v] = np.exp(normalize(value))
        return dict(
            marginals=marginals,
            iterations=iteration,
            residual=residual,
            converged=residual <= tolerance,
            variables=len(self.variables),
            factors=len(self.factors),
            damping=damping,
        )

    def decisions(self, marginals, confidence=0.8):
        """Unresolved is an abstention decision, never an extra world sense."""
        return {
            v: (
                self.variables[v].candidates[int(np.argmax(p))]
                if float(np.max(p)) >= confidence
                else "UNRESOLVED"
            )
            for v, p in marginals.items()
        }
