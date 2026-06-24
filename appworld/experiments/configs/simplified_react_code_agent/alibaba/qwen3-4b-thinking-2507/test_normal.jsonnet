local experiment_prompts_path = std.extVar("APPWORLD_EXPERIMENT_PROMPTS_PATH");
local experiment_configs_path = std.extVar("APPWORLD_EXPERIMENT_CONFIGS_PATH");
local experiment_code_path = std.extVar("APPWORLD_EXPERIMENT_CODE_PATH");
{
    "type": "simplified",
    "config": {
        "agent": {
            "type": "simplified_react_code_agent",
            "model_config": {
                "client_name": "openai",
                "api_type": "chat_completions",
                "base_url": std.extVar("MODEL_SERVER_URL") + "/v1",
                "api_key_env_name": "NO_API_KEY",
                "name": std.extVar("SERVED_MODEL_NAME"),
                "temperature": 0.0,
                "seed": 100,
                "drop_reasoning_content": true,
                "max_completion_tokens": 4096,
                "cost_per_token": {
                    "input_cache_hit": 0.0,
                    "input_cache_miss": 0.0,
                    "input_cache_write": 0.0,
                    "output": 0.0,
                },
                "retry_after_n_seconds": 15,
                "use_cache": false,
                "max_retries": 100,
            },
            "appworld_config": {
                "random_seed": 100,
                "raise_on_extra_parameters": true,
            },
            "logger_config": {
                "color": true,
                "verbose": true,
            },
            "usage_tracker_config": {
                "max_cost_overall": 1000,
                "max_cost_per_task": 10,
                "max_output_tokens_per_task": 100000,
            },
            "prompt_file_path": experiment_prompts_path + "/react_code_agent/instructions.txt",
            "ignore_multiple_calls": true,
            "max_prompt_length": 50000,
            "max_output_length": 48000,
            "max_steps": 50,
            "log_lm_calls": true,
            "skip_if_finished": false,
        },
        "dataset": "test_normal",
    },
    "metadata": {
        "model": {
            "file_name": "qwen3-4b-thinking-2507",
            "humanized_name": "Qwen3 4B Thinking 2507",
            "precise_name": "Qwen3-4B-Thinking-2507",
            "creator": "alibaba",
            "provider": "vllm",
        },
        "agent": {
            "file_name": "simplified_react_code_agent",
            "humanized_name": "ReAct Code Agent",
        },
    },
}
