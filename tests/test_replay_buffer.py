import os
from nested_lora.replay_buffer import ReplayBuffer


def test_replay_buffer_add_and_persistence(tmp_path):
    buffer_file = tmp_path / "replay.jsonl"
    rb = ReplayBuffer(filepath=str(buffer_file), max_size=5)

    samples = [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(3)]
    rb.add(samples)

    assert len(rb.buffer) == 3
    assert os.path.exists(buffer_file)

    # Verify reload from persisted file
    rb_reloaded = ReplayBuffer(filepath=str(buffer_file), max_size=5)
    assert len(rb_reloaded.buffer) == 3


def test_replay_buffer_respects_max_size(tmp_path):
    buffer_file = tmp_path / "replay_max.jsonl"
    rb = ReplayBuffer(filepath=str(buffer_file), max_size=5)

    samples = [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(20)]
    rb.add(samples)

    assert len(rb.buffer) == 5
    assert rb.seen_count == 20

    rb_reloaded = ReplayBuffer(filepath=str(buffer_file), max_size=5)
    assert len(rb_reloaded.buffer) == 5
    assert rb_reloaded.seen_count == 20


def test_replay_buffer_sampling(tmp_path):
    buffer_file = tmp_path / "replay_sample.jsonl"
    rb = ReplayBuffer(filepath=str(buffer_file), max_size=10)

    assert rb.sample(3) == []

    rb.add([{"prompt": f"p{i}", "response": f"r{i}"} for i in range(5)])
    sampled = rb.sample(3)
    assert len(sampled) == 3
    assert len(rb.sample(10)) == 5
