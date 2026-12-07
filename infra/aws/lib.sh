# shellcheck shell=bash
# Shared helpers for the infra/aws scripts. Source, do not run.
# Needs: aws CLI v2 (signed in, `aws login`), terraform, python3.

AWS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$AWS_DIR/terraform"
# shellcheck disable=SC2034 # used by the scripts that source this file
REPO_ROOT="$(cd "$AWS_DIR/../.." && pwd)"

die() { echo "error: $*" >&2; exit 1; }

# Terraform outputs. tf_load reads them once, from `terraform output -json`,
# or in GitHub Actions, which cannot read the state, from LECHUZA_TF_OUTPUTS:
# the non-sensitive outputs as JSON, stored in the repo by
# infra/aws/github-vars.sh. tf_out and tf_out_or then answer from that copy.
# TF_OUTPUTS holds it as one JSON object of name to text, TF_OUTPUTS_FROM says
# where it came from, for the messages, and TF_OUTPUTS_NAMES which names
# tf_load checked. Unset first: an exported TF_OUTPUTS in the caller's
# environment would otherwise stay exported and hand every output, the
# database URL among them, to each command the script runs.
unset TF_OUTPUTS TF_OUTPUTS_FROM TF_OUTPUTS_NAMES
TF_OUTPUTS=""
TF_OUTPUTS_FROM=""
TF_OUTPUTS_NAMES=""
_TF_PY='
import json, os, sys

source = os.environ["TF_OUTPUTS_FROM"]


def text(value):
    # As `terraform output -raw` prints a string, bool or number; JSON otherwise.
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def missing(name):
    if source == "LECHUZA_TF_OUTPUTS":
        return (f"terraform output {name} is missing from LECHUZA_TF_OUTPUTS; apply the Terraform"
                " that adds it, then run infra/aws/github-vars.sh (docs/DEPLOY.md)")
    return f"terraform output {name} is missing from the state; run terraform apply (docs/DEPLOY.md)"


def require(outputs, names):
    errors = [missing(name) if name not in outputs else f"terraform output {name} is empty"
              for name in names if not outputs.get(name)]
    if errors:
        sys.exit("\n".join("error: " + error for error in errors))


mode, args = sys.argv[1], sys.argv[2:]
if mode == "load":
    try:
        data = json.load(sys.stdin)
        if not isinstance(data, dict):
            raise ValueError
        if source != "LECHUZA_TF_OUTPUTS":
            data = {name: output["value"] for name, output in data.items()}
    except (ValueError, TypeError, KeyError):
        sys.exit(f"error: {source} is not a JSON object of Terraform outputs; "
                 + ("rerun infra/aws/github-vars.sh (docs/DEPLOY.md)" if source == "LECHUZA_TF_OUTPUTS"
                    else "check `terraform output -json`"))
    outputs = {name: text(value) for name, value in data.items() if value is not None}
    require(outputs, args)
    print(json.dumps(outputs))
else:
    outputs = json.load(sys.stdin)
    name = args[0]
    if mode == "get_or" and name not in outputs:
        print(f"terraform output {name} is not set; using \"{args[1]}\"", file=sys.stderr)
        print(args[1])
    else:
        if mode == "get":
            require(outputs, [name])
        print(outputs[name])
'

# tf_load NAME...: read the outputs once and fail, naming each one, if any
# NAME is missing or empty. Call it at the top of a script with every NAME the
# script uses, so that it stops before doing anything rather than partway:
# a $(tf_out NAME) in a heredoc, an argument or an environment prefix does
# not stop a script under set -e when it fails.
tf_load() {
  local json
  if [ -n "${LECHUZA_TF_OUTPUTS:-}" ]; then
    tf_load_json LECHUZA_TF_OUTPUTS "$LECHUZA_TF_OUTPUTS" "$@"
  else
    json="$(terraform -chdir="$TF_DIR" output -json)" || die "could not read the Terraform outputs"
    tf_load_json state "$json" "$@"
  fi
}

# tf_load_json FROM JSON NAME...: tf_load from outputs the caller has already
# read: FROM is state for the text of `terraform output -json`, or
# LECHUZA_TF_OUTPUTS for that variable's.
tf_load_json() {
  local from="$1" json="$2"
  shift 2
  TF_OUTPUTS="$(printf '%s' "$json" | TF_OUTPUTS_FROM="$from" python3 -c "$_TF_PY" load "$@")" || return
  TF_OUTPUTS_FROM="$from"
  TF_OUTPUTS_NAMES=" $* "
}

# tf_out NAME: one output as plain text; missing or empty fails. Once a
# script has called tf_load, NAME must be one it checked, so that a new
# $(tf_out NAME) fails the first time it runs rather than only when NAME
# goes missing. Without a tf_load, tf_out loads and checks NAME itself.
tf_out() {
  [ -n "$TF_OUTPUTS" ] || tf_load "$1" || return
  case "$TF_OUTPUTS_NAMES" in
    *" $1 "*) ;;
    *) die "tf_out $1: add $1 to the script's tf_load, which checks every output it uses up front" ;;
  esac
  printf '%s' "$TF_OUTPUTS" | TF_OUTPUTS_FROM="$TF_OUTPUTS_FROM" python3 -c "$_TF_PY" get "$1"
}

# tf_out_or NAME DEFAULT: like tf_out, but DEFAULT (and a note) when the
# outputs have no such key, as outputs from before NAME existed do not, and
# an empty value is returned as it is. Any other failure is still a failure.
tf_out_or() {
  [ -n "$TF_OUTPUTS" ] || tf_load || return
  printf '%s' "$TF_OUTPUTS" | TF_OUTPUTS_FROM="$TF_OUTPUTS_FROM" python3 -c "$_TF_PY" get_or "$1" "$2"
}

# ssm_run TITLE SCRIPT: run SCRIPT as root on the host through Session
# Manager, wait for it, print its output, and fail if it failed.
ssm_run() {
  local title="$1" script="$2" instance region params cmd_id status
  instance="$(tf_out instance_id)"
  region="$(tf_out region)"
  params="$(SCRIPT="$script" python3 -c 'import json, os; print(json.dumps({"commands": [os.environ["SCRIPT"]], "executionTimeout": ["1800"]}))')"
  cmd_id="$(aws ssm send-command --region "$region" --instance-ids "$instance" \
    --document-name AWS-RunShellScript --comment "lechuza: $title" \
    --parameters "$params" --query Command.CommandId --output text)"
  echo "-> $title (ssm $cmd_id)"
  while :; do
    sleep 5
    status="$(aws ssm get-command-invocation --region "$region" --command-id "$cmd_id" \
      --instance-id "$instance" --query Status --output text 2>/dev/null || echo Pending)"
    case "$status" in
      Pending|InProgress|Delayed) continue ;;
      *) break ;;
    esac
  done
  aws ssm get-command-invocation --region "$region" --command-id "$cmd_id" \
    --instance-id "$instance" --query '[StandardOutputContent, StandardErrorContent]' --output text
  [ "$status" = "Success" ] || die "$title: $status"
}
