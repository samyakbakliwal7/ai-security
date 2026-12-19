import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from agent_app import ask 


def call_api(prompt, options, context):


    try:
        answer = ask(prompt, options["config"]["guarded"])
        return {"output" : answer}
    except Exception as e:
        return {"error" : str(e)}