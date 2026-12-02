"""Sparse numerical tabular Q-learning over a finite sampled action bank."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


class SparseQAgent:
    def __init__(self, action_low, action_high, *, seed=42, candidates=64,
                 precision=4, alpha=.15, gamma=.99, epsilon_start=1.,
                 epsilon_end=.05, epsilon_decay_steps=80_000, initial_q=0.,
                 observation_size=10):
        self.rng = np.random.default_rng(seed)
        self.seed, self.precision = int(seed), int(precision)
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.epsilon_start, self.epsilon_end = float(epsilon_start), float(epsilon_end)
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.initial_q = float(initial_q)
        self.observation_size=int(observation_size)
        low, high = np.asarray(action_low, np.float32), np.asarray(action_high, np.float32)
        if low.shape != (2,) or high.shape != (2,) or np.any(low >= high):
            raise ValueError('Expected two-dimensional continuous action bounds')
        if candidates < 2 or precision < 0 or not 0 <= gamma <= 1 or alpha <= 0 or self.observation_size<1:
            raise ValueError('Invalid Q-learning configuration')
        self.actions = self.rng.uniform(low, high, size=(int(candidates), 2)).astype(np.float32)
        # A mathematically valid neutral action is present without assigning it a name.
        self.actions[0] = np.array([low[0], 0.], np.float32)
        self.action_bank_sha256 = hashlib.sha256(self.actions.tobytes()).hexdigest()
        self.table: dict[tuple[float, ...], np.ndarray] = {}
        self.visits: dict[tuple[float, ...], np.ndarray] = {}
        self.steps = 0; self.unique_state_actions = 0

    def key(self, observation):
        obs = np.asarray(observation, np.float32)
        if obs.shape != (self.observation_size,) or not np.isfinite(obs).all():
            raise ValueError(f'Q agent expects finite {self.observation_size}D observation')
        return tuple(np.round(obs.astype(np.float64), self.precision).tolist())

    def values(self, key):
        return self.table.setdefault(key, np.full(len(self.actions), self.initial_q, dtype=np.float32))

    def act(self, observation, *, explore=True):
        key = self.key(observation)
        new_state = key not in self.table
        q = self.values(key)
        epsilon = self.epsilon()
        index = int(self.rng.integers(len(self.actions))) if explore and self.rng.random() < epsilon else int(self.rng.choice(np.flatnonzero(q == q.max())))
        visits = self.visits.setdefault(key, np.zeros(len(self.actions), dtype=np.uint32))
        if visits[index] == 0: self.unique_state_actions += 1
        visits[index] += 1
        return self.actions[index].copy(), {'state_key': key, 'action_index': index,
            'epsilon': epsilon, 'q_before': float(q[index]), 'state_action_visits': int(visits[index]),
            'new_state': new_state}

    def epsilon(self, step=None):
        n = self.steps if step is None else int(step)
        f = min(1., max(0., n / max(1, self.epsilon_decay_steps)))
        return self.epsilon_start + f * (self.epsilon_end-self.epsilon_start)

    def update(self, observation, action_index, reward, next_observation, terminated):
        key, nxt = self.key(observation), self.key(next_observation)
        q = self.values(key); old = float(q[action_index])
        target = float(reward) if terminated else float(reward)+self.gamma*float(self.values(nxt).max())
        td = target-old; q[action_index] = old+self.alpha*td
        self.steps += 1
        return {'q_before': old, 'q_after': float(q[action_index]), 'td_error': td,
                'table_entries': len(self.table)*len(self.actions),
                'unique_states': len(self.table), 'unique_state_actions': self.unique_state_actions,
                'epsilon': self.epsilon()}

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'schema': 2, 'seed': self.seed, 'precision': self.precision,
            'observation_size':self.observation_size,
            'alpha': self.alpha, 'gamma': self.gamma, 'epsilon_start': self.epsilon_start,
            'epsilon_end': self.epsilon_end, 'epsilon_decay_steps': self.epsilon_decay_steps,
            'initial_q': self.initial_q, 'actions': self.actions, 'action_bank_sha256': self.action_bank_sha256,
            'table': self.table, 'visits': self.visits, 'steps': self.steps,
            'unique_state_actions':self.unique_state_actions,
            'rng_state': self.rng.bit_generator.state}
        with path.open('wb') as f: pickle.dump(payload, f, protocol=5)
        return path

    @classmethod
    def load(cls, path):
        with Path(path).open('rb') as f: p = pickle.load(f)
        a = cls(p['actions'].min(axis=0), p['actions'].max(axis=0), seed=p['seed'],
            candidates=len(p['actions']), precision=p['precision'], alpha=p['alpha'], gamma=p['gamma'],
            epsilon_start=p['epsilon_start'], epsilon_end=p['epsilon_end'],
            epsilon_decay_steps=p['epsilon_decay_steps'], initial_q=p['initial_q'],
            observation_size=p.get('observation_size',10))
        a.actions = p['actions']; a.action_bank_sha256 = p['action_bank_sha256']
        a.table, a.visits, a.steps = p['table'], p['visits'], p['steps']
        a.unique_state_actions=p.get('unique_state_actions',int(sum(np.count_nonzero(v) for v in a.visits.values())))
        a.rng.bit_generator.state = p['rng_state']
        if hashlib.sha256(a.actions.tobytes()).hexdigest() != a.action_bank_sha256:
            raise ValueError('Q checkpoint action-bank hash mismatch')
        return a
