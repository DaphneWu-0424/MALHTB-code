import os

from dotenv import load_dotenv


load_dotenv()
os.environ["NO_API_KEY"] = "__empty__"
os.environ["LITELLM_LOG"] = "ERROR"

try:
    import litellm

    litellm.drop_params = False
    litellm.turn_off_message_logging = True
    litellm.suppress_debug_info = True
except Exception:  # pydantic v1 env: litellm optional for OpenAI/vLLM client
    litellm = None
