import argparse
import sys

from botocore.config import Config
from botocore.exceptions import ClientError
from strands import Agent
from strands.models import BedrockModel
from strands.multiagent import GraphBuilder

REGION_NAME = "eu-north-1"
MODEL_ID = "amazon.nova-lite-v1:0"
DEFAULT_PROMPT = (
    "Design a serverless event-driven order processing backend in AWS eu-north-1 "
    "that ingests customer orders via an HTTP API, persists order state, processes "
    "orders asynchronously with failure handling, and notifies downstream consumers."
)


def create_model() -> BedrockModel:
    """Create a shared BedrockModel instance configured for eu-north-1."""
    client_config = Config(
        retries={"max_attempts": 5, "mode": "adaptive"},
    )
    return BedrockModel(
        model_id=MODEL_ID,
        region_name=REGION_NAME,
        max_tokens=1024,
        boto_client_config=client_config,
    )


def build_architecture_graph(model: BedrockModel):
    """Build a sequential multi-agent graph: Researcher -> Technical Reviewer -> Final Summarizer."""
    researcher = Agent(
        name="researcher",
        model=model,
        callback_handler=None,
        system_prompt=(
            "You are a cloud solutions researcher. Analyze the architectural prompt and "
            "propose a concrete, single-Region AWS architecture in eu-north-1. Cover "
            "component selection, request and event flow, data storage, and key assumptions. "
            "Keep your response structured and concise."
        ),
    )

    technical_reviewer = Agent(
        name="technical_reviewer",
        model=model,
        callback_handler=None,
        system_prompt=(
            "You are a principal AWS technical reviewer. Review the proposed architecture "
            "provided from the previous step. Identify concrete gaps, security risks, "
            "reliability or scaling bottlenecks, idempotency or failure-handling issues, "
            "and cost drivers. Provide prioritized, actionable recommendations."
        ),
    )

    final_summarizer = Agent(
        name="final_summarizer",
        model=model,
        callback_handler=None,
        system_prompt=(
            "You are a technical lead producing an executive summary. Synthesize the "
            "researcher's architecture proposal and the technical reviewer's critique into "
            "a clear, concise final brief with three sections: Recommended Architecture, "
            "Key Risks and Mitigations, and Immediate Next Steps."
        ),
    )

    builder = GraphBuilder()
    builder.add_node(researcher, "researcher")
    builder.add_node(technical_reviewer, "technical_reviewer")
    builder.add_node(final_summarizer, "final_summarizer")

    builder.add_edge("researcher", "technical_reviewer")
    builder.add_edge("technical_reviewer", "final_summarizer")
    builder.set_entry_point("researcher")
    builder.set_execution_timeout(300)

    return builder.build()


def run_workflow(prompt: str) -> None:
    """Execute the multi-agent architecture review graph and print each stage."""
    model = create_model()
    graph = build_architecture_graph(model)
    result = graph(prompt)

    order = " -> ".join(node.node_id for node in result.execution_order)
    print(f"Workflow status: {result.status}")
    print(f"Execution order: {order}")
    print(f"Completed nodes: {result.completed_nodes}/{result.total_nodes}")

    for node in result.execution_order:
        node_result = result.results[node.node_id]
        print(f"\n=== {node.node_id.upper()} ===")
        print(str(node_result.result).strip())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a sequential Strands multi-agent AWS architecture review workflow."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Architectural prompt to analyze.",
    )
    args = parser.parse_args()

    try:
        run_workflow(args.prompt)
        return 0
    except ClientError as exc:
        print(f"Bedrock error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
