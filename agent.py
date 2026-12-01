import sys

from botocore.config import Config
from botocore.exceptions import ClientError
from strands import Agent, tool
from strands.models import BedrockModel

REGION_NAME = "eu-north-1"
MODEL_ID = "amazon.nova-lite-v1:0"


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


def create_agent() -> Agent:
    """Create a starter Strands agent backed by Amazon Bedrock in eu-north-1."""
    client_config = Config(
        retries={"max_attempts": 5, "mode": "adaptive"},
    )
    bedrock_model = BedrockModel(
        model_id=MODEL_ID,
        region_name=REGION_NAME,
        max_tokens=1024,
        boto_client_config=client_config,
    )
    return Agent(
        model=bedrock_model,
        tools=[letter_counter],
    )


def main() -> int:
    agent = create_agent()
    try:
        agent("How many times does the letter 'r' appear in the word 'strawberry'?")
        return 0
    except ClientError as exc:
        print(f"Bedrock error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
