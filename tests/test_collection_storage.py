import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from roboforge.collection.storage import allocate_episode, write_json


def test_concurrent_attempts_and_tasks_share_one_run(tmp_path):
    tasks = ["libero_spatial_task/0", "libero_spatial_task/1"] * 4
    with ThreadPoolExecutor(max_workers=8) as pool:
        episodes = list(pool.map(lambda task: allocate_episode(tmp_path, task, 45, "pilot-A"), tasks))
    assert len(set(episodes)) == len(tasks)
    root = tmp_path / "pilot-A"
    assert json.loads((root / "run.json").read_text()) == {"schema_version": 1, "run_id": "pilot-A"}
    assert len(list(root.rglob("task.json"))) == 2
    for task, episode in zip(tasks, episodes):
        meta = json.loads((episode / "episode.json").read_text())
        assert meta["run_id"] == root.name and meta["task_id"] == task and meta["init_id"] == 45
        assert episode == root / "tasks/libero_spatial_task" / f"task_{int(task[-1]):02d}" / "episodes" / meta["episode_id"]


@pytest.mark.parametrize("run_id", ["../a", "a/b", "..", "LPT1", "ledger.csv"])
def test_invalid_or_occupied_run_id(tmp_path, run_id):
    (tmp_path / "ledger.csv").write_text("existing ledger")
    with pytest.raises((ValueError, OSError)):
        allocate_episode(tmp_path, "libero_object_task/2", 4, run_id)
    assert list(tmp_path.iterdir()) == [tmp_path / "ledger.csv"]


def test_legacy_directory_and_invalid_task(tmp_path):
    legacy = tmp_path / "old"
    legacy.mkdir()
    (legacy / "gateway").mkdir()
    with pytest.raises(ValueError):
        allocate_episode(tmp_path, "suite/0", 45, "old")
    with pytest.raises(ValueError):
        allocate_episode(tmp_path, "../0", 45, "new")
    assert not (legacy / "run.json").exists()
    assert not (tmp_path / "new").exists()


def test_json_update_preserves_prior_record_on_error(tmp_path):
    path = tmp_path / "record.json"
    write_json(path, {"result": 1})
    with pytest.raises(ValueError):
        write_json(path, {"result": float("nan")})
    assert json.loads(path.read_text()) == {"result": 1}
    assert list(tmp_path.iterdir()) == [path]
