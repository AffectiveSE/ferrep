"""Trusted, single-file external adapter contract."""
import importlib.util
import json
from typing import Protocol
from .media import sha256_string
from .storage import ContractError, canonical


class AdapterV1(Protocol):
    api_version: int

    def __init__(self, *, config: dict, classes: list[str], seed: int): ...

    def train_epoch(self, samples: list[dict], *, epoch: int) -> None: ...

    def predict(self, samples: list[dict]) -> list[dict]: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


def load(path, class_name, *, config, classes, seed, mode, api_version=1, assets=None):
    spec = importlib.util.spec_from_file_location('ferrep_selected_external_adapter', path)
    if spec is None or spec.loader is None:
        raise ContractError('Cannot load adapter')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, class_name)
    if cls.api_version != api_version:
        raise ContractError('Unsupported adapter API')
    options = dict(assets=assets or {}) if api_version == 3 else {}
    model = cls(config=config, classes=list(classes), seed=seed, **options)
    if api_version == 3:
        required = ['predict', 'save_state', 'load_state', 'state_fingerprint']
    else:
        required = ['predict', 'state_dict', 'load_state_dict']
    if mode == 'train_eval':
        required.append('train_epoch')
    if any(not callable(getattr(model, name, None)) for name in required):
        raise ContractError('Incomplete adapter contract')
    return model


def state_identity(model):
    if model.api_version == 3:
        value = model.state_fingerprint()
        sha256_string(value)
        return value
    return canonical(model.state_dict())


def predict(model, rows):
    before = state_identity(model)
    inputs = json.loads(canonical([dict(id=r['id'], input=r['input']) for r in rows]))
    result = model.predict(inputs)
    if state_identity(model) != before:
        raise ContractError('predict() changed adapter state')
    return result
