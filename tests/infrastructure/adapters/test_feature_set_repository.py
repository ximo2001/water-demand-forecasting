import pytest

from water_prediction.infrastructure.adapters.feature_set_repository import FeatureSetRepository


def test_save_then_load_round_trips_the_feature_list(tmp_path):
    repo = FeatureSetRepository(tmp_path / "sets.json")
    features = ["lag_1", "hour", "rolling_mean_24"]

    repo.save("xgboost", "permutation", 3, features)

    assert repo.load("xgboost", "permutation", 3) == features
    assert repo.has("xgboost", "permutation", 3)
    assert not repo.has("xgboost", "permutation", 5)


def test_multiple_models_rankings_and_k_coexist_in_one_file(tmp_path):
    repo = FeatureSetRepository(tmp_path / "sets.json")

    repo.save("xgboost", "permutation", 3, ["a", "b", "c"])
    repo.save("xgboost", "treeshap", 3, ["a", "c", "d"])
    repo.save("mlp", "permutation", 2, ["a", "b"])

    assert repo.load("xgboost", "permutation", 3) == ["a", "b", "c"]
    assert repo.load("xgboost", "treeshap", 3) == ["a", "c", "d"]
    assert repo.load("mlp", "permutation", 2) == ["a", "b"]


def test_load_missing_entry_raises_keyerror(tmp_path):
    repo = FeatureSetRepository(tmp_path / "sets.json")

    with pytest.raises(KeyError):
        repo.load("xgboost", "permutation", 25)


def test_load_from_absent_file_is_a_clean_keyerror_not_a_crash(tmp_path):
    repo = FeatureSetRepository(tmp_path / "does_not_exist.json")

    with pytest.raises(KeyError):
        repo.load("xgboost", "permutation", 25)
    assert not repo.has("xgboost", "permutation", 25)
