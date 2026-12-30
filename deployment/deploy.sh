#!/usr/bin/env bash
# Deploy a private, single-host demo into an existing AWS network.
set -euo pipefail
: "${VPC_ID:?Set VPC_ID}" "${SUBNET_ID:?Set SUBNET_ID with outbound internet access}"
stack="${STACK_NAME:-aegis-risk}"
cd "$(dirname "$0")/.."
version=$(cat artifacts/active)
test -s "artifacts/$version/bundle.joblib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
COPYFILE_DISABLE=1 tar -czf "$tmp/release.tar.gz" --exclude=node_modules --exclude=dist --exclude=__pycache__ \
  Dockerfile .dockerignore compose.yaml fraud frontend deployment reports/capacity.json reports/rolling.json reports/rolling-7d.json reports/rolling-30d.json reports/maturity.json reports/stream-load.json reports/stream-stress.json pyproject.toml uv.lock artifacts/active "artifacts/$version"
aws cloudformation deploy --stack-name "$stack" --template-file deployment/aws.yaml \
  --parameter-overrides "Vpc=$VPC_ID" "PublicSubnet=$SUBNET_ID" --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset
output() {
  aws cloudformation describe-stacks --stack-name "$stack" --output text \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue"
}
bucket=$(output Bucket)
instance=$(output Instance)
aws s3 cp "$tmp/release.tar.gz" "s3://$bucket/release.tar.gz"
for attempt in {1..60}; do
  if [[ $(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$instance" \
    --query 'InstanceInformationList[0].PingStatus' --output text) == Online ]]; then break; fi
  sleep 10
done
commands=$(cat <<SCRIPT
{"commands":["set -eu","cloud-init status --wait || test -f /opt/aegis/ready","cd /opt/aegis","test -f ready","aws s3 cp s3://$bucket/release.tar.gz /tmp/aegis.tar.gz","tar xzf /tmp/aegis.tar.gz","docker compose build api","docker compose up -d --wait --wait-timeout 180"],"executionTimeout":["1800"]}
SCRIPT
)
command_id=$(aws ssm send-command --instance-ids "$instance" --document-name AWS-RunShellScript \
  --parameters "$commands" --query Command.CommandId --output text)
for attempt in {1..190}; do
  sleep 10
  status=$(aws ssm get-command-invocation --command-id "$command_id" --instance-id "$instance" --query Status --output text)
  case "$status" in
    Success) echo "Connect with aws ssm start-session --target $instance --document-name AWS-StartPortForwardingSession --parameters 'portNumber=8000,localPortNumber=8000'"; exit 0;;
    InProgress|Pending|Delayed) continue;;
    *) aws ssm get-command-invocation --command-id "$command_id" --instance-id "$instance"; exit 1;;
  esac
done
echo "Timed out waiting for SSM command $command_id" >&2
exit 1
