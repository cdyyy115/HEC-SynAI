"""Load only the resources required by the selected chemistry tool."""
from dataclasses import dataclass
from functools import cached_property

from .config import SynAISettings, load_settings


@dataclass
class RuntimeContext:
    settings: SynAISettings

    @cached_property
    def rxn_db(self):
        from tools.rxn_retrieval import load_reaction_database
        return load_reaction_database(self.settings.rxn_db_path)

    @cached_property
    def name_cache(self):
        from tools.condition_pred import load_name_cache
        return load_name_cache(self.settings.name_cache_path)

    @cached_property
    def condition_db(self):
        import pandas as pd
        return pd.read_parquet(self.settings.condition_db_path, engine="pyarrow")


def build_runtime_context() -> RuntimeContext:
    return RuntimeContext(load_settings())
