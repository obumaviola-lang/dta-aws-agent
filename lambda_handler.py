import base64
import json
import logging
import os

from botocore.config import Config
from botocore.exceptions import ClientError
from strands import Agent, tool
from strands.models import BedrockModel

logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

REGION_NAME = os.environ.get("BEDROCK_REGION", "eu-north-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
MAX_TOKENS = int(os.environ.get("BEDROCK_MAX_TOKENS", "1024"))
MAX_PROMPT_LENGTH = 4000

# Reuse BedrockModel (and its underlying boto3 bedrock-runtime client) across warm starts.
CLIENT_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
)
BEDROCK_MODEL = BedrockModel(
    model_id=MODEL_ID,
    region_name=REGION_NAME,
    max_tokens=MAX_TOKENS,
    streaming=False,
    boto_client_config=CLIENT_CONFIG,
)


@tool
def letter_counter(word: str, letter: str) -> int:
    """Count occurrences of a specific letter in a word (case-insensitive).

    Args:
        word: The word or phrase to inspect.
        letter: A single letter to count.

    Returns:
        The number of times the letter appears in the word.
    """
    if not isinstance(word, str) or not isinstance(letter, str):
        raise ValueError("Both 'word' and 'letter' must be strings.")
    if len(letter) != 1:
        raise ValueError("'letter' must be a single character.")
    return word.lower().count(letter.lower())


def _json_response(status_code: int, payload: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _parse_prompt(event: dict) -> str:
    raw_body = event.get("body")
    if raw_body is None:
        raise ValueError("Request body is required.")
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    if isinstance(raw_body, str):
        data = json.loads(raw_body)
    elif isinstance(raw_body, dict):
        data = raw_body
    else:
        raise ValueError("Request body must be a JSON object.")

    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("'prompt' must be a non-empty string.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(f"'prompt' must not exceed {MAX_PROMPT_LENGTH} characters.")
    return prompt.strip()


def handler(event: dict, context) -> dict:
    """AWS Lambda Function URL handler invoking the Strands agent."""
    method = (
        event.get("requestContext", {})
        .get("http", {})
        .get("method", "POST")
        .upper()
    )
    if method != "POST":
        return _json_response(405, {"error": "Method not allowed. Use HTTP POST."})

    try:
        prompt = _parse_prompt(event)
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        return _json_response(400, {"error": str(exc)})

    try:
        # Create a fresh Agent per request to avoid leaking message history across warm invocations.
        agent = Agent(
            model=BEDROCK_MODEL,
            tools=[letter_counter],
            callback_handler=None,
            system_prompt=(
                "You are a concise AWS assistant running on AWS Lambda with Amazon Bedrock "
                "in eu-north-1. Use available tools when helpful."
            ),
        )
        result = agent(prompt)
        return _json_response(
            200,
            {
                "response": str(result).strip(),
                "model_id": MODEL_ID,
                "region": REGION_NAME,
            },
        )
    except ClientError:
        logger.exception("Amazon Bedrock invocation failed.")
        return _json_response(502, {"error": "Upstream Bedrock invocation failed."})
    except Exception:
        logger.exception("Unhandled error during agent invocation.")
        return _json_response(500, {"error": "Internal server error."})
