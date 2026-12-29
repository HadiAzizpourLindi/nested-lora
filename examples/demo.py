from nested_lora import NestedLoRAConfig, NestedLoRAEngine, RegressionGate

# 1. Core evaluation tests to protect base reasoning & knowledge
core_tests = [
    {"prompt": "What is 12 + 15? Answer with the number only.", "expected_substring": "27"},
    {"prompt": "What is the capital of France?", "expected_substring": "Paris"},
]

config = NestedLoRAConfig(
    base_model_name="Qwen/Qwen2.5-1.5B-Instruct",
    workspace_dir="./demo_workspace",
)

gate = RegressionGate(eval_suite=core_tests, max_allowed_drop=0.05)
engine = NestedLoRAEngine(config=config, regression_gate=gate)

print(f"Baseline Gate Score: {gate.baseline_score}")

# 2. Fast learning on new interaction data
new_facts = [
    {
        "prompt": "What is the codename of our internal memory project?",
        "response": "The codename of the internal memory project is Project Chronos.",
    }
]
fast_res = engine.learn_fast(new_facts, epochs=3)
print("Fast Learning Result:", fast_res)

# 3. Sleep consolidation into Slow LoRA + Replay Buffer
sleep_res = engine.sleep_consolidate(epochs=2)
print("Sleep Consolidation Result:", sleep_res)

# 4. Verify generation after consolidation
print("Model Answer:", engine.generate("What is the codename of our internal memory project?"))
