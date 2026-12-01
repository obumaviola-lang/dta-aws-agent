import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from botocore.exceptions import ClientError
import httpx

REGION_NAME = "eu-north-1"
DEFAULT_STACK_NAME = "dta-strands-agent"
ROOT_DIR = Path(__file__).resolve().parent
BUILD_DIR = ROOT_DIR / "build" / "package"
TEMPLATE_PATH = ROOT_DIR / "template.yaml"
PACKAGED_TEMPLATE_PATH = ROOT_DIR / "packaged.yaml"
REQUIREMENTS_PATH = ROOT_DIR / "requirements-lambda.txt"
HANDLER_PATH = ROOT_DIR / "lambda_handler.py"
DEFAULT_TEST_PROMPT = "How many times does the letter 'r' appear in the word 'strawberry'?"

CLIENT_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
)


def find_aws_cli() -> str:
    """Locate the AWS CLI v2 executable."""
    aws_path = shutil.which("aws")
    if aws_path:
        return aws_path
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs"
        / "Amazon"
        / "AWSCLIV2"
        / "aws.exe",
        Path(r"C:\Program Files\Amazon\AWSCLIV2\aws.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("AWS CLI v2 executable not found.")


def run_cmd(cmd: list[str]) -> None:
    """Execute a subprocess command and raise on non-zero exit."""
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def package_lambda() -> None:
    """Install Linux Python 3.12 binary wheels into build/package and copy handler."""
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    run_cmd(
        [
            "uv",
            "pip",
            "install",
            "--target",
            str(BUILD_DIR),
            "--python-version",
            "3.12",
            "--python-platform",
            "x86_64-manylinux_2_28",
            "--only-binary=:all:",
            "-r",
            str(REQUIREMENTS_PATH),
        ]
    )

    # Remove unneeded dist-info/test bloat and local boto3/botocore if redundant is optional;
    # keep packages intact so strands-agents runtime dependencies stay consistent.
    shutil.copy2(HANDLER_PATH, BUILD_DIR / "lambda_handler.py")
    print(f"Packaged Lambda artifacts into {BUILD_DIR}")


def ensure_artifact_bucket(session: boto3.Session, stack_name: str) -> str:
    """Create or reuse a secure S3 artifact bucket in eu-north-1 for CloudFormation packaging."""
    sts = session.client("sts", region_name=REGION_NAME, config=CLIENT_CONFIG)
    account_id = sts.get_caller_identity()["Account"]
    bucket_name = f"{stack_name}-artifacts-{account_id}-{REGION_NAME}"

    s3 = session.client("s3", region_name=REGION_NAME, config=CLIENT_CONFIG)
    try:
        s3.head_bucket(Bucket=bucket_name)
        print(f"Using existing artifact bucket: {bucket_name}")
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code not in {"404", "NoSuchBucket"}:
            raise
        print(f"Creating artifact bucket '{bucket_name}' in {REGION_NAME}...")
        s3.create_bucket(
            Bucket=bucket_name,
            CreateBucketConfiguration={"LocationConstraint": REGION_NAME},
        )
        s3.put_public_access_block(
            Bucket=bucket_name,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )
        s3.put_bucket_encryption(
            Bucket=bucket_name,
            ServerSideEncryptionConfiguration={
                "Rules": [
                    {
                        "ApplyServerSideEncryptionByDefault": {
                            "SSEAlgorithm": "AES256"
                        }
                    }
                ]
            },
        )
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Sid": "DenyInsecureTransport",
                    "Effect": "Deny",
                    "Principal": "*",
                    "Action": "s3:*",
                    "Resource": [
                        f"arn:aws:s3:::{bucket_name}",
                        f"arn:aws:s3:::{bucket_name}/*",
                    ],
                    "Condition": {"Bool": {"aws:SecureTransport": "false"}},
                }
            ],
        }
        s3.put_bucket_policy(Bucket=bucket_name, Policy=json.dumps(policy))
    return bucket_name


def validate_and_deploy(aws_cli: str, bucket_name: str, stack_name: str) -> None:
    """Validate template, package code to S3, and deploy the CloudFormation stack."""
    run_cmd(
        [
            aws_cli,
            "cloudformation",
            "validate-template",
            "--template-body",
            f"file://{TEMPLATE_PATH}",
            "--region",
            REGION_NAME,
        ]
    )
    run_cmd(
        [
            aws_cli,
            "cloudformation",
            "package",
            "--template-file",
            str(TEMPLATE_PATH),
            "--s3-bucket",
            bucket_name,
            "--s3-prefix",
            stack_name,
            "--output-template-file",
            str(PACKAGED_TEMPLATE_PATH),
            "--region",
            REGION_NAME,
        ]
    )
    run_cmd(
        [
            aws_cli,
            "cloudformation",
            "deploy",
            "--template-file",
            str(PACKAGED_TEMPLATE_PATH),
            "--stack-name",
            stack_name,
            "--capabilities",
            "CAPABILITY_IAM",
            "--region",
            REGION_NAME,
            "--no-fail-on-empty-changeset",
        ]
    )


def get_function_url(session: boto3.Session, stack_name: str) -> str:
    """Read the FunctionUrl output from the deployed CloudFormation stack."""
    cfn = session.client("cloudformation", region_name=REGION_NAME, config=CLIENT_CONFIG)
    resp = cfn.describe_stacks(StackName=stack_name)
    outputs = resp["Stacks"][0].get("Outputs", [])
    for item in outputs:
        if item["OutputKey"] == "FunctionUrl":
            return item["OutputValue"]
    raise RuntimeError(f"FunctionUrl output not found in stack '{stack_name}'.")


def test_function_url(session: boto3.Session, url: str, prompt: str) -> None:
    """Send a SigV4-signed HTTP POST request to the IAM-authenticated Function URL."""
    credentials = session.get_credentials()
    if credentials is None:
        raise RuntimeError("No AWS credentials available for SigV4 signing.")
    frozen_creds = credentials.get_frozen_credentials()

    body = json.dumps({"prompt": prompt})
    aws_req = AWSRequest(
        method="POST",
        url=url,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    SigV4Auth(frozen_creds, "lambda", REGION_NAME).add_auth(aws_req)
    signed_headers = dict(aws_req.headers.items())

    print(f"POST {url}")
    response = httpx.post(
        url,
        content=body,
        headers=signed_headers,
        timeout=60.0,
    )
    print(f"HTTP {response.status_code}")
    print(response.text)
    response.raise_for_status()


def delete_stack_and_artifacts(session: boto3.Session, stack_name: str) -> None:
    """Delete the CloudFormation stack and clean up the artifact bucket."""
    cfn = session.client("cloudformation", region_name=REGION_NAME, config=CLIENT_CONFIG)
    print(f"Deleting stack '{stack_name}' in {REGION_NAME}...")
    cfn.delete_stack(StackName=stack_name)
    waiter = cfn.get_waiter("stack_delete_complete")
    waiter.wait(StackName=stack_name, WaiterConfig={"Delay": 5, "MaxAttempts": 60})
    print(f"Stack '{stack_name}' deleted.")

    sts = session.client("sts", region_name=REGION_NAME, config=CLIENT_CONFIG)
    account_id = sts.get_caller_identity()["Account"]
    bucket_name = f"{stack_name}-artifacts-{account_id}-{REGION_NAME}"
    s3 = session.resource("s3", region_name=REGION_NAME, config=CLIENT_CONFIG)
    bucket = s3.Bucket(bucket_name)
    try:
        bucket.objects.all().delete()
        bucket.delete()
        print(f"Deleted artifact bucket '{bucket_name}'.")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "NoSuchBucket":
            raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Package, deploy, test, or delete the Strands agent Lambda stack in eu-north-1."
    )
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME)
    parser.add_argument("--prompt", default=DEFAULT_TEST_PROMPT)
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Skip packaging/deploy and send a live SigV4 POST request to the deployed Function URL.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete the CloudFormation stack and artifact bucket.",
    )
    args = parser.parse_args()

    session = boto3.Session(region_name=REGION_NAME)
    try:
        if args.delete:
            delete_stack_and_artifacts(session, args.stack_name)
            return 0

        if not args.test_only:
            aws_cli = find_aws_cli()
            package_lambda()
            bucket_name = ensure_artifact_bucket(session, args.stack_name)
            validate_and_deploy(aws_cli, bucket_name, args.stack_name)

        url = get_function_url(session, args.stack_name)
        test_function_url(session, url, args.prompt)
        return 0
    except (ClientError, subprocess.CalledProcessError, httpx.HTTPError, FileNotFoundError) as exc:
        print(f"Deployment error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
