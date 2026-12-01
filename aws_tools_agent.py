import argparse
from datetime import datetime, timezone
import json
import sys

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from strands import Agent, tool
from strands.models import BedrockModel

REGION_NAME = "eu-north-1"
MODEL_ID = "amazon.nova-lite-v1:0"
TABLE_NAME = "dta-agent-notes"
DEFAULT_PROMPT = (
    "First list the S3 buckets in eu-north-1. Next, save a research note with topic "
    "'eu-north-1-bedrock' and summary 'Verified Strands agent with Amazon Nova Lite and "
    "DynamoDB on-demand table in eu-north-1.'. Finally, retrieve the saved notes for "
    "topic 'eu-north-1-bedrock' and report both the S3 bucket list and retrieved note."
)

CLIENT_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
)
S3_CLIENT = boto3.client("s3", region_name=REGION_NAME, config=CLIENT_CONFIG)
DYNAMODB_RESOURCE = boto3.resource(
    "dynamodb", region_name=REGION_NAME, config=CLIENT_CONFIG
)
DYNAMODB_CLIENT = DYNAMODB_RESOURCE.meta.client
NOTES_TABLE = DYNAMODB_RESOURCE.Table(TABLE_NAME)


def ensure_notes_table() -> None:
    """Provision the on-demand DynamoDB table in eu-north-1 if it does not exist."""
    try:
        DYNAMODB_CLIENT.create_table(
            TableName=TABLE_NAME,
            KeySchema=[
                {"AttributeName": "topic", "KeyType": "HASH"},
                {"AttributeName": "timestamp", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "topic", "AttributeType": "S"},
                {"AttributeName": "timestamp", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        print(f"Creating DynamoDB table '{TABLE_NAME}' in {REGION_NAME}...")
    except DYNAMODB_CLIENT.exceptions.ResourceInUseException:
        print(f"DynamoDB table '{TABLE_NAME}' already exists in {REGION_NAME}.")

    waiter = DYNAMODB_CLIENT.get_waiter("table_exists")
    waiter.wait(
        TableName=TABLE_NAME,
        WaiterConfig={"Delay": 2, "MaxAttempts": 30},
    )
    print(f"DynamoDB table '{TABLE_NAME}' is active in {REGION_NAME}.")


def delete_notes_table() -> None:
    """Delete the temporary DynamoDB table in eu-north-1 and wait until removed."""
    try:
        DYNAMODB_CLIENT.delete_table(TableName=TABLE_NAME)
        print(f"Deleting DynamoDB table '{TABLE_NAME}' in {REGION_NAME}...")
    except DYNAMODB_CLIENT.exceptions.ResourceNotFoundException:
        print(f"DynamoDB table '{TABLE_NAME}' does not exist in {REGION_NAME}.")
        return

    waiter = DYNAMODB_CLIENT.get_waiter("table_not_exists")
    waiter.wait(
        TableName=TABLE_NAME,
        WaiterConfig={"Delay": 2, "MaxAttempts": 30},
    )
    print(f"DynamoDB table '{TABLE_NAME}' deleted in {REGION_NAME}.")


@tool
def list_s3_buckets() -> str:
    """List Amazon S3 buckets located in eu-north-1.

    Returns:
        A JSON string containing the Region, bucket count, and bucket metadata.
    """
    paginator = S3_CLIENT.get_paginator("list_buckets")
    buckets = []
    for page in paginator.paginate(BucketRegion=REGION_NAME):
        for bucket in page.get("Buckets", []):
            created = bucket.get("CreationDate")
            buckets.append(
                {
                    "name": bucket["Name"],
                    "creation_date": created.isoformat() if created else None,
                }
            )
    return json.dumps(
        {"region": REGION_NAME, "count": len(buckets), "buckets": buckets}
    )


@tool
def save_research_note(
    topic: str,
    summary: str,
    timestamp: str | None = None,
) -> str:
    """Save a research note JSON item to the DynamoDB table in eu-north-1.

    Args:
        topic: Non-empty topic key for the research note.
        summary: Non-empty summary text for the note.
        timestamp: Optional ISO-8601 UTC timestamp; defaults to current UTC time.

    Returns:
        A JSON string representing the stored research note.
    """
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("'topic' must be a non-empty string.")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("'summary' must be a non-empty string.")
    if timestamp is not None and (not isinstance(timestamp, str) or not timestamp.strip()):
        raise ValueError("'timestamp' must be a non-empty string when provided.")

    note = {
        "topic": topic.strip()[:256],
        "summary": summary.strip()[:4000],
        "timestamp": (
            timestamp.strip()[:64]
            if timestamp
            else datetime.now(timezone.utc).isoformat()
        ),
    }
    NOTES_TABLE.put_item(Item=note)
    return json.dumps({"saved": True, "region": REGION_NAME, "table": TABLE_NAME, "note": note})


@tool
def get_research_notes(topic: str | None = None) -> str:
    """Retrieve saved research notes from the DynamoDB table in eu-north-1.

    Args:
        topic: Optional topic to query. When omitted, returns all notes in the table.

    Returns:
        A JSON string containing the matching research notes.
    """
    if topic is not None and not isinstance(topic, str):
        raise ValueError("'topic' must be a string when provided.")

    items: list[dict] = []
    cleaned_topic = topic.strip() if topic else ""
    if cleaned_topic:
        paginator = DYNAMODB_CLIENT.get_paginator("query")
        for page in paginator.paginate(
            TableName=TABLE_NAME,
            KeyConditionExpression="topic = :topic",
            ExpressionAttributeValues={":topic": cleaned_topic},
            ScanIndexForward=False,
        ):
            items.extend(page.get("Items", []))
    else:
        paginator = DYNAMODB_CLIENT.get_paginator("scan")
        for page in paginator.paginate(TableName=TABLE_NAME):
            items.extend(page.get("Items", []))

    return json.dumps(
        {
            "region": REGION_NAME,
            "table": TABLE_NAME,
            "count": len(items),
            "notes": items,
        }
    )


def create_agent() -> Agent:
    """Create a Strands agent with BedrockModel and eu-north-1 AWS tools."""
    bedrock_model = BedrockModel(
        model_id=MODEL_ID,
        region_name=REGION_NAME,
        max_tokens=1024,
        boto_client_config=CLIENT_CONFIG,
    )
    return Agent(
        model=bedrock_model,
        tools=[list_s3_buckets, save_research_note, get_research_notes],
        system_prompt=(
            "You are an AWS research assistant operating strictly in eu-north-1. "
            "Use your tools to list S3 buckets and save or retrieve research notes "
            "from the DynamoDB table."
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a Strands agent with eu-north-1 S3 and DynamoDB tools."
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt to run with the agent.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete the temporary DynamoDB table in eu-north-1.",
    )
    args = parser.parse_args()

    try:
        if args.cleanup and args.prompt is None:
            delete_notes_table()
            return 0

        ensure_notes_table()
        try:
            agent = create_agent()
            agent(args.prompt or DEFAULT_PROMPT)
        finally:
            if args.cleanup:
                delete_notes_table()
        return 0
    except ClientError as exc:
        print(f"AWS error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
