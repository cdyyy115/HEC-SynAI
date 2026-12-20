"""Independent AiZynth expansion policy: neural USPTO plus explicit new rules."""
import json
import math
from collections import Counter
from pathlib import Path

from aizynthfinder.chem import TemplatedRetroReaction
from aizynthfinder.context.policy.expansion_strategies import ExpansionStrategy, TemplateBasedExpansionStrategy
from .prepare_templates import compile_template


class CustomTemplateStrategy(ExpansionStrategy):
    _required_kwargs = ['custom_templates']

    def __init__(self, key, config, **kwargs):
        super().__init__(key, config, **kwargs)
        with Path(kwargs['custom_templates']).open(encoding='utf-8') as stream:
            self.templates = [json.loads(line) for line in stream]
        if not self.templates or len({r['template_id'] for r in self.templates}) != len(self.templates):
            raise ValueError('Empty template library or duplicate IDs')
        if any(int(r['support']) < 1 for r in self.templates):
            raise ValueError('Template support must be positive')
        self.templates.sort(key=lambda r: (-r['support'], r['template_id']))
        self.cutoff = int(kwargs.get('custom_cutoff', 25))
        self.max_applications = int(kwargs.get('max_applications', 100))
        if self.cutoff < 1 or self.max_applications < self.cutoff:
            raise ValueError('Require max_applications >= custom_cutoff >= 1')
        self.queries = {}
        self._cache = {}
        self.stats = Counter()
        self.error_examples = []

    def reset_cache(self):
        self._cache.clear()
        self.stats.clear()
        self.error_examples.clear()

    def _find_templates(self, mol):
        # Cache only indices; reaction objects must retain each new TreeMolecule parent.
        key = mol.smiles
        if key in self._cache:
            return self._cache[key]
        matched, attempts = [], 0
        for index, row in enumerate(self.templates):
            self.stats['queries_checked'] += 1
            if index not in self.queries:
                self.queries[index] = compile_template(row['retro_template'])
            if not mol.rd_mol.HasSubstructMatch(self.queries[index], useChirality=False):
                continue
            self.stats['substructure_matches'] += 1
            attempts += 1
            reaction = self._reaction(mol, index)
            try:
                if reaction.reactants:
                    matched.append(index)
                    self.stats['applicable_templates'] += 1
            except (ValueError, RuntimeError, KeyError) as exc:
                self.stats['application_exceptions'] += 1
                if len(self.error_examples) < 20:
                    self.error_examples.append({'template_id': row['template_id'], 'error': str(exc)})
            if len(matched) >= self.cutoff or attempts >= self.max_applications:
                self.stats['cutoff_reached'] += 1
                break
        self._cache[key] = matched
        return matched

    def _reaction(self, mol, index):
        row = self.templates[index]
        return TemplatedRetroReaction(mol, smarts=row['retro_template'], use_rdchiral=True,
                                     metadata={'policy_name': self.key, 'template_code': row['template_id'],
                                               'template': row['retro_template'], 'template_sources': row['sources'],
                                               'support': row['support'], 'prior_kind': 'log1p_support_heuristic'})

    def get_actions(self, molecules, cache_molecules=None):
        actions, priors = [], []
        for mol in molecules:
            indices = self._find_templates(mol)
            weights = [math.log1p(self.templates[i]['support']) for i in indices]
            total = sum(weights)
            for index, weight in zip(indices, weights):
                reaction = self._reaction(mol, index)
                reaction.metadata['policy_probability'] = weight / total
                actions.append(reaction)
                priors.append(weight / total)
        return actions, priors


class MixedTemplateStrategy(ExpansionStrategy):
    _required_kwargs = ['model', 'template', 'custom_templates']

    def __init__(self, key, config, **kwargs):
        super().__init__(key, config, **kwargs)
        self.weight = float(kwargs.get('custom_weight', 0.2))
        if not 0 <= self.weight <= 1:
            raise ValueError('custom_weight must be between 0 and 1')
        self.uspto = TemplateBasedExpansionStrategy('uspto', config, **kwargs) if self.weight < 1 else None
        self.custom = CustomTemplateStrategy('custom', config, **kwargs) if self.weight > 0 else None

    def reset_cache(self):
        for strategy in (self.uspto, self.custom):
            if strategy is not None:
                strategy.reset_cache()

    def get_actions(self, molecules, cache_molecules=None):
        actions, priors = [], []
        for mol in molecules:
            left, lp = self.uspto.get_actions([mol], cache_molecules) if self.uspto else ([], [])
            right, rp = self.custom.get_actions([mol]) if self.custom else ([], [])
            groups = [(left, lp, 1 - self.weight), (right, rp, self.weight)]
            total_mass = sum(mass for acts, _, mass in groups if acts)
            for acts, values, mass in groups:
                if not acts:
                    continue
                total = sum(values)
                if not math.isfinite(total) or total <= 0:
                    raise ValueError('Non-positive/invalid expansion prior sum')
                actions.extend(acts)
                priors.extend(float(p) / total * mass / total_mass for p in values)
        return actions, priors
