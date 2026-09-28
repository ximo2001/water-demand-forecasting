import json
from pathlib import Path


class FeatureSetRepository:
    """The single reader/writer for `fase1_feature_sets.json`, the record of which exact input
    features feed each `(model, ranking, K)` case in the Fase 1 experiments.

    Layout: `{model: {ranking: {"<k>": [feature names in X.columns order]}}}`. Every downstream
    script (K-sweep, CQR, cross-utility, pre-COVID) loads its column subset from here instead of
    re-deriving it from a ranking CSV, so the exact feature set of a published result is one
    lookup away and can't silently drift.
    """

    def __init__(self, path: Path | str):
        self._path = Path(path)

    def _read(self) -> dict:
        if not self._path.exists():
            return {}
        return json.loads(self._path.read_text())

    def load(self, model: str, ranking: str, k: int) -> list[str]:
        data = self._read()
        try:
            return list(data[model][ranking][str(k)])
        except KeyError as exc:
            raise KeyError(f"no feature set for model={model!r} ranking={ranking!r} k={k}") from exc

    def save(self, model: str, ranking: str, k: int, feature_names: list[str]) -> None:
        data = self._read()
        data.setdefault(model, {}).setdefault(ranking, {})[str(k)] = list(feature_names)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

    def has(self, model: str, ranking: str, k: int) -> bool:
        data = self._read()
        return str(k) in data.get(model, {}).get(ranking, {})
