#!/usr/bin/env bash
set -u
set -o pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_local_test_report.sh [options]

Options:
  -r, --report-root PATH    Report root directory (default: test-reports)
  --no-plots                Disable default physics plot harvesting and zip creation.
  --nrss-backend NAME       Export NRSS_BACKEND=NAME inside each test step.
  --nrss-path ID            Select the maintained compact tensor path or a historical alias.
  --cmd "COMMAND"           Add a command to run in the project's uv environment.
  --skip-defaults           Skip the standard report suite and run only explicitly
                            provided --cmd commands.
  --repeat N                Repeat each explicit --cmd command N times (default: 1).
  --stop-on-fail            Stop after first failing step.
  -h, --help                Show this help.

Environment overrides:
  UV_PROJECT_ENVIRONMENT       Location of the project environment (default: .venv).
  NRSS_TEST_BACKEND             Same as --nrss-backend.
  NRSS_TEST_PATH                Same as --nrss-path.

Behavior:
  By default, the standard local report runs four steps:
    1. Environment Snapshot
    2. Smoke Tests (CPU Fast)
    3. cupy_tensor_coeff GPU Smoke
    4. cupy_tensor_coeff Physics Validation
  Physics Validation Tests also harvest any generated graphical-abstract PNGs
  into per-path subdirectories under the per-run report directory.
  Any explicit --cmd commands are appended afterward.
  Use --skip-defaults to run only the explicit commands.
  Use --repeat N to repeat each explicit command N times.

Examples:
  scripts/run_local_test_report.sh
  scripts/run_local_test_report.sh --cmd "python -m pytest -m 'not slow' -q"
  scripts/run_local_test_report.sh --skip-defaults --repeat 10 \\
    --cmd "python -m pytest tests/validation/test_analytical_2d_disk_form_factor.py -q"
  scripts/run_local_test_report.sh --cmd "python -m pytest tests/smoke -m gpu -q"
  scripts/run_local_test_report.sh --no-plots
EOF
}

ENV_NAME="${NRSS_TEST_ENV:-}"
REPORT_ROOT="test-reports"
STOP_ON_FAIL=0
SKIP_DEFAULTS=0
CUSTOM_REPEAT_COUNT=1
WRITE_PHYSICS_PLOTS=1
CYRSOXS_CLI_DIR="${NRSS_TEST_CYRSOXS_CLI_DIR:-${NRSS_TEST_PATH_PREPEND:-}}"
CYRSOXS_PYBIND_DIR="${NRSS_TEST_CYRSOXS_PYBIND_DIR:-${NRSS_TEST_PYTHONPATH_PREPEND:-}}"
NRSS_BACKEND_NAME="${NRSS_TEST_BACKEND:-${NRSS_BACKEND:-}}"
NRSS_PATH_NAME="${NRSS_TEST_PATH:-${NRSS_PATH:-}}"
PEER_PATH_IDS=("legacy_cyrsoxs" "cupy_tensor_coeff" "cupy_direct_polarization")
declare -a TEST_CMDS=()
ORIG_ARGS=("$@")
declare -a VISIBLE_GPU_IDS=()
PARALLEL_LANE_MODE="serial"
PRIMARY_GPU_ID="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -e|--env)
      ENV_NAME="${2:-}"
      shift 2
      ;;
    -r|--report-root)
      REPORT_ROOT="${2:-}"
      shift 2
      ;;
    --no-plots)
      WRITE_PHYSICS_PLOTS=0
      shift
      ;;
    --cyrsoxs-cli-dir)
      CYRSOXS_CLI_DIR="${2:-}"
      shift 2
      ;;
    --cyrsoxs-pybind-dir)
      CYRSOXS_PYBIND_DIR="${2:-}"
      shift 2
      ;;
    --nrss-backend)
      NRSS_BACKEND_NAME="${2:-}"
      shift 2
      ;;
    --nrss-path)
      NRSS_PATH_NAME="${2:-}"
      shift 2
      ;;
    --cmd)
      TEST_CMDS+=("${2:-}")
      shift 2
      ;;
    --skip-defaults)
      SKIP_DEFAULTS=1
      shift
      ;;
    --repeat)
      CUSTOM_REPEAT_COUNT="${2:-}"
      shift 2
      ;;
    --stop-on-fail)
      STOP_ON_FAIL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$CUSTOM_REPEAT_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "--repeat expects a positive integer, got: ${CUSTOM_REPEAT_COUNT}" >&2
  exit 2
fi

if [[ -n "$NRSS_PATH_NAME" ]]; then
  case "$NRSS_PATH_NAME" in
    legacy_cyrsoxs|cupy_direct_polarization)
      if [[ "${NRSS_LOCAL_TEST_REPORT_IN_ENV:-0}" == "1" ]]; then
        echo "NRSS report path $NRSS_PATH_NAME is deprecated. Use cupy_tensor_coeff." >&2
      fi
      ;;
    cupy_tensor_coeff)
      ;;
    *)
      echo "--nrss-path expects one of: ${PEER_PATH_IDS[*]}, got: ${NRSS_PATH_NAME}" >&2
      exit 2
      ;;
  esac
fi

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "Run this script inside a git repository." >&2
  exit 2
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 2

if [[ "${NRSS_LOCAL_TEST_REPORT_IN_ENV:-0}" != "1" ]]; then
  SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  export NRSS_LOCAL_TEST_REPORT_IN_ENV=1
  exec uv run --locked --project "$REPO_ROOT" bash "$SCRIPT_PATH" "${ORIG_ARGS[@]}"
fi

if [[ -n "$ENV_NAME" ]]; then
  echo "NRSS report --env/NRSS_TEST_ENV is deprecated. Set UV_PROJECT_ENVIRONMENT to select a uv environment." >&2
fi
if [[ -n "$CYRSOXS_CLI_DIR" || -n "$CYRSOXS_PYBIND_DIR" ]]; then
  echo "NRSS report CyRSoXS path overrides are deprecated. The report uses the CuPy compact R2C route." >&2
fi

TIMESTAMP_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
REPORT_DIR="${REPORT_ROOT%/}/${TIMESTAMP_UTC}"
mkdir -p "$REPORT_DIR"

RUN_LOG="$REPORT_DIR/run.log"
SUMMARY_MD="$REPORT_DIR/summary.md"
METADATA_TXT="$REPORT_DIR/metadata.txt"
STEPS_TSV="$REPORT_DIR/steps.tsv"
SMOKE_CATALOG_TSV="$REPORT_DIR/smoke_catalog.tsv"
PHYSICS_CATALOG_TSV="$REPORT_DIR/physics_catalog.tsv"
NRSS_RESOLUTION_TSV="$REPORT_DIR/nrss_resolution.tsv"
VALIDATION_REFERENCE_MANIFEST_TSV="$REPORT_DIR/validation_reference_manifest.tsv"
GRAPHICAL_ABSTRACTS_DIR="$REPORT_DIR/graphical-abstracts"
GRAPHICAL_ABSTRACTS_ZIP="$REPORT_DIR/graphical-abstracts.zip"
PATH_LANE_STATE_DIR="$REPORT_DIR/path-lanes"

: > "$RUN_LOG"
: > "$STEPS_TSV"
mkdir -p "$PATH_LANE_STATE_DIR"

log() {
  local msg="$1"
  printf '%s\n' "$msg" | tee -a "$RUN_LOG"
}

slugify() {
  echo "$1" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '_' | sed 's/^_//;s/_$//'
}

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

gpu_csv_from_array() {
  local IFS=","
  printf '%s' "$*"
}

discover_visible_gpu_ids() {
  local raw_visible="${CUDA_VISIBLE_DEVICES:-}"
  local token
  local -a discovered_ids=()

  if [[ -n "$raw_visible" ]]; then
    IFS=',' read -r -a discovered_ids <<< "$raw_visible"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    mapfile -t discovered_ids < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
  fi

  VISIBLE_GPU_IDS=()
  for token in "${discovered_ids[@]}"; do
    token="$(trim_whitespace "$token")"
    if [[ -n "$token" ]]; then
      VISIBLE_GPU_IDS+=("$token")
    fi
  done

  if [[ ${#VISIBLE_GPU_IDS[@]} -eq 0 ]]; then
    VISIBLE_GPU_IDS=("0")
  fi
}

build_inner_cmd() {
  local cmd="$1"
  local inner_cmd

  inner_cmd="$cmd"
  if [[ -n "$NRSS_BACKEND_NAME" ]]; then
    local backend_arg
    printf -v backend_arg "%q" "$NRSS_BACKEND_NAME"
    inner_cmd="export NRSS_BACKEND=$backend_arg"$'\n'"$inner_cmd"
  fi
  if [[ -n "$NRSS_PATH_NAME" ]]; then
    inner_cmd="export NRSS_PATH=\"${NRSS_PATH_NAME}\""$'\n'"$inner_cmd"
  fi

  printf '%s' "$inner_cmd"
}

write_metadata() {
  local git_sha git_branch git_dirty visible_gpus detected_gpus default_paths
  git_sha="$(git rev-parse HEAD)"
  git_branch="$(git rev-parse --abbrev-ref HEAD)"
  if git diff --quiet && git diff --cached --quiet; then
    git_dirty="clean"
  else
    git_dirty="dirty"
  fi
  visible_gpus="${CUDA_VISIBLE_DEVICES:-${PRIMARY_GPU_ID}}"
  detected_gpus="$(gpu_csv_from_array "${VISIBLE_GPU_IDS[@]}")"
  default_paths="$(printf '%s,' "${DEFAULT_RUN_PATHS[@]}")"
  default_paths="${default_paths%,}"

  {
    echo "timestamp_utc=$TIMESTAMP_UTC"
    echo "repo_root=$REPO_ROOT"
    echo "git_branch=$git_branch"
    echo "git_sha=$git_sha"
    echo "git_worktree=$git_dirty"
    echo "uv_environment=${VIRTUAL_ENV:-}"
    echo "legacy_env_requested=$ENV_NAME"
    echo "cuda_visible_devices=$visible_gpus"
    echo "detected_visible_gpu_ids=$detected_gpus"
    echo "path_lane_execution_mode=$PARALLEL_LANE_MODE"
    echo "default_run_paths=$default_paths"
    echo "skip_defaults=$SKIP_DEFAULTS"
    echo "custom_repeat_count=$CUSTOM_REPEAT_COUNT"
    echo "write_physics_plots=$WRITE_PHYSICS_PLOTS"
    echo "nrss_backend_requested=$NRSS_BACKEND_NAME"
    echo "nrss_backend=cupy-rsoxs"
    echo "nrss_path_requested=$NRSS_PATH_NAME"
    echo "nrss_path=cupy_tensor_coeff"
    echo "nrss_resolution_tsv=$NRSS_RESOLUTION_TSV"
    echo "validation_reference_manifest_tsv=$VALIDATION_REFERENCE_MANIFEST_TSV"
    echo "graphical_abstracts_dir=$GRAPHICAL_ABSTRACTS_DIR"
    echo "graphical_abstracts_zip=$GRAPHICAL_ABSTRACTS_ZIP"
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "nvidia_smi=present"
      nvidia-smi -L || true
    else
      echo "nvidia_smi=not_found"
    fi
  } > "$METADATA_TXT"
}

capture_nrss_resolution() {
  local probe_cmd inner_cmd

  probe_cmd=$'python - <<\'PY\'\nimport importlib\nimport subprocess\nfrom pathlib import Path\n\n\ndef safe(value):\n    if value is None:\n        return \"\"\n    return str(value).replace(\"\\t\", \" \").replace(\"\\n\", \" \").strip()\n\n\ndef git_provenance(path_str):\n    if not path_str:\n        return \"\", \"\"\n    try:\n        path = Path(path_str).resolve()\n    except Exception:\n        return \"\", \"\"\n\n    start = path if path.is_dir() else path.parent\n    for candidate in (start, *start.parents):\n        root = subprocess.run(\n            [\"git\", \"-C\", str(candidate), \"rev-parse\", \"--show-toplevel\"],\n            check=False,\n            stdout=subprocess.PIPE,\n            stderr=subprocess.PIPE,\n            text=True,\n            timeout=2,\n        )\n        if root.returncode != 0:\n            continue\n        root_path = root.stdout.strip()\n        branch = subprocess.run(\n            [\"git\", \"-C\", root_path, \"rev-parse\", \"--abbrev-ref\", \"HEAD\"],\n            check=False,\n            stdout=subprocess.PIPE,\n            stderr=subprocess.PIPE,\n            text=True,\n            timeout=2,\n        )\n        sha = subprocess.run(\n            [\"git\", \"-C\", root_path, \"rev-parse\", \"HEAD\"],\n            check=False,\n            stdout=subprocess.PIPE,\n            stderr=subprocess.PIPE,\n            text=True,\n            timeout=2,\n        )\n        return branch.stdout.strip(), sha.stdout.strip()\n    return \"\", \"\"\n\n\nprint(\"resolved_name\\tresolved_path\\tversion\\tgit_branch\\tgit_sha\\tstatus\")\ntry:\n    mod = importlib.import_module(\"NRSS\")\nexcept Exception as exc:\n    print(f\"NRSS\\t\\t\\t\\t\\tIMPORT_FAILED:{exc.__class__.__name__}\")\nelse:\n    path = safe(getattr(mod, \"__file__\", \"\"))\n    version = safe(getattr(mod, \"__version__\", \"\"))\n    branch, sha = git_provenance(path)\n    print(\"\\t\".join([\"NRSS\", path, version, branch, sha, \"OK\"]))\nPY'
  inner_cmd="$(build_inner_cmd "$probe_cmd")"

  if ! bash -c "$inner_cmd" > "$NRSS_RESOLUTION_TSV" 2>> "$RUN_LOG"; then
    cat > "$NRSS_RESOLUTION_TSV" <<'EOF'
resolved_name	resolved_path	version	git_branch	git_sha	status
NRSS					PROBE_FAILED
EOF
    log "NRSS resolution probe failed; see $RUN_LOG for details."
  fi
}

build_validation_reference_manifest() {
  python - "$REPO_ROOT" "$VALIDATION_REFERENCE_MANIFEST_TSV" <<'PY'
import hashlib
import pathlib
import sys

repo_root = pathlib.Path(sys.argv[1]).resolve()
out_path = pathlib.Path(sys.argv[2]).resolve()
data_root = repo_root / "tests" / "validation" / "data"

rows = []
if data_root.exists():
    for path in sorted(p for p in data_root.rglob("*") if p.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relpath = path.relative_to(repo_root).as_posix()
        rows.append((relpath, str(path.stat().st_size), digest))

with out_path.open("w", encoding="utf-8") as f:
    f.write("path\tsize_bytes\tsha256\n")
    for row in rows:
        f.write("\t".join(row) + "\n")
PY
}

build_smoke_catalog() {
  python - "$SMOKE_CATALOG_TSV" <<'PY'
import ast
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
test_file = pathlib.Path("tests/smoke/test_smoke.py")

if not test_file.exists():
    out.write_text("", encoding="utf-8")
    raise SystemExit(0)

tree = ast.parse(test_file.read_text(encoding="utf-8"))
rows = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
        doc = (ast.get_docstring(node) or "").strip().splitlines()
        summary = doc[0] if doc else ""
        markers = []
        for dec in node.decorator_list:
            # Matches patterns like @pytest.mark.gpu / @pytest.mark.cpu
            if (
                isinstance(dec, ast.Attribute)
                and isinstance(dec.value, ast.Attribute)
                and isinstance(dec.value.value, ast.Name)
                and dec.value.value.id == "pytest"
                and dec.value.attr == "mark"
            ):
                markers.append(dec.attr)
        rows.append((node.lineno, node.name, ",".join(markers), summary))

rows.sort(key=lambda r: r[0])
with out.open("w", encoding="utf-8") as f:
    for _, name, marker_csv, summary in rows:
        f.write(f"{name}\t{marker_csv}\t{summary}\n")
PY
}

build_physics_catalog() {
  python - "$PHYSICS_CATALOG_TSV" <<'PY'
import ast
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
validation_dir = pathlib.Path("tests/validation")

if not validation_dir.exists():
    out.write_text("", encoding="utf-8")
    raise SystemExit(0)

rows = []
for test_file in sorted(validation_dir.glob("test_*.py")):
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        markers = []
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Attribute)
                and isinstance(dec.value, ast.Attribute)
                and isinstance(dec.value.value, ast.Name)
                and dec.value.value.id == "pytest"
                and dec.value.attr == "mark"
            ):
                markers.append(dec.attr)
        if "physics_validation" not in markers:
            continue
        doc = (ast.get_docstring(node) or "").strip().splitlines()
        summary = "<br>".join(line.strip() for line in doc if line.strip())
        rows.append((str(test_file), node.lineno, node.name, ",".join(markers), summary))

rows.sort(key=lambda r: (r[0], r[1]))
with out.open("w", encoding="utf-8") as f:
    for test_file, _, name, marker_csv, summary in rows:
        f.write(f"{test_file}\t{name}\t{marker_csv}\t{summary}\n")
PY
}

run_test_step() {
  local step_name="$1"
  local cmd="$2"
  local step_index="$3"
  local steps_file="${4:-$STEPS_TSV}"
  local visible_gpu="${5-${CUDA_VISIBLE_DEVICES-$PRIMARY_GPU_ID}}"
  local slug log_file case_file start_ts end_ts duration status rc result_line cmd_oneline inner_cmd

  slug="$(slugify "$step_name")"
  log_file="$REPORT_DIR/step-$(printf '%02d' "$step_index")-${slug}.log"
  case_file="$REPORT_DIR/step-$(printf '%02d' "$step_index")-${slug}.cases.tsv"

  log ""
  log "==> [$step_index] $step_name"
  log "    Command: $cmd"
  start_ts="$(date +%s)"

  inner_cmd="$(build_inner_cmd "$cmd")"
  CUDA_VISIBLE_DEVICES="$visible_gpu" bash -c "$inner_cmd" > "$log_file" 2>&1
  rc=$?

  end_ts="$(date +%s)"
  duration=$((end_ts - start_ts))
  if [[ $rc -eq 0 ]]; then
    status="PASS"
  else
    status="FAIL"
  fi

  result_line="$(grep -E "([0-9]+ (passed|failed|error|errors|skipped|xfailed|xpassed)|no tests ran)" "$log_file" | tail -n 1 || true)"
  if [[ -z "$result_line" ]]; then
    result_line="$(tail -n 1 "$log_file" | tr -d '\r' || true)"
  fi
  result_line="${result_line//$'\t'/ }"
  cmd_oneline="${cmd//$'\n'/ }"
  cmd_oneline="${cmd_oneline//$'\t'/ }"
  cmd_oneline="$(echo "$cmd_oneline" | tr -s ' ')"

  python - "$log_file" "$case_file" <<'PY'
import pathlib
import re
import sys

log_path = pathlib.Path(sys.argv[1])
case_path = pathlib.Path(sys.argv[2])
pat = re.compile(
    r"::(test_[A-Za-z0-9_]+)(?:\[[^\]]+\])?\s+"
    r"(PASSED|FAILED|SKIPPED|XFAILED|XPASSED|ERROR)\b"
)
seen = {}
for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
    m = pat.search(line)
    if m:
        seen[m.group(1)] = m.group(2)

with case_path.open("w", encoding="utf-8") as f:
    for name, case_status in seen.items():
        f.write(f"{name}\t{case_status}\n")
PY

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$step_index" "$step_name" "$status" "$duration" "$log_file" "$cmd_oneline" "$result_line" "$case_file" >> "$steps_file"

  log "    Status: $status (exit=$rc, ${duration}s)"
  log "    Log: $log_file"
  if [[ -n "$result_line" ]]; then
    log "    Result: $result_line"
  fi

  return "$rc"
}

append_sorted_step_files() {
  local merged_file="$PATH_LANE_STATE_DIR/merged-steps.tsv"
  cat "$@" | sort -t $'\t' -k1,1n > "$merged_file"
  cat "$merged_file" >> "$STEPS_TSV"
}

run_path_lane() {
  local path_id="$1"
  local gpu_id="$2"
  local smoke_step="$3"
  local physics_step="$4"
  local steps_file="$5"
  local harvest_root_for_path zip_path_for_path physics_cmd rc

  rc=0
  harvest_root_for_path="$GRAPHICAL_ABSTRACTS_DIR/$path_id"
  zip_path_for_path="$REPORT_DIR/graphical-abstracts-${path_id}.zip"
  physics_cmd="python scripts/run_physics_validation_suite.py --repo-root \"$REPO_ROOT\" --catalog \"$PHYSICS_CATALOG_TSV\" --harvest-root \"$harvest_root_for_path\" --zip-path \"$zip_path_for_path\" --nrss-path \"$path_id\""
  if [[ $WRITE_PHYSICS_PLOTS -eq 0 ]]; then
    physics_cmd="$physics_cmd --no-plots"
  fi

  run_test_step \
    "Smoke Tests (GPU) [$path_id]" \
    "python -m pytest tests/smoke -m gpu -v --nrss-path \"$path_id\"" \
    "$smoke_step" \
    "$steps_file" \
    "$gpu_id" || rc=1

  if [[ $rc -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
    return "$rc"
  fi

  run_test_step \
    "Physics Validation Tests [$path_id]" \
    "$physics_cmd" \
    "$physics_step" \
    "$steps_file" \
    "$gpu_id" || rc=1

  return "$rc"
}

generate_summary() {
  local pass_count fail_count total git_sha git_branch
  total="$(wc -l < "$STEPS_TSV" | tr -d ' ')"
  pass_count="$(awk -F'\t' '$3=="PASS"{c++} END{print c+0}' "$STEPS_TSV")"
  fail_count="$(awk -F'\t' '$3=="FAIL"{c++} END{print c+0}' "$STEPS_TSV")"
  git_sha="$(git rev-parse --short HEAD)"
  git_branch="$(git rev-parse --abbrev-ref HEAD)"

  {
    echo "## NRSS Local Test Report"
    echo ""
    echo "- Timestamp (UTC): $TIMESTAMP_UTC"
    echo "- Branch: $git_branch"
    echo "- Commit: $git_sha"
    echo "- uv environment: ${VIRTUAL_ENV:-}"
    echo "- Report dir: $REPORT_DIR"
    echo "- Skip defaults: $SKIP_DEFAULTS"
    echo "- Custom repeat count: $CUSTOM_REPEAT_COUNT"
    echo "- NRSS backend: ${NRSS_BACKEND_NAME:-"(default resolution)"}"
    echo "- NRSS path: ${DEFAULT_RUN_PATHS[*]}"
    echo "- Steps passed: $pass_count/$total"
    echo "- Steps failed: $fail_count/$total"
    echo ""
    echo "| Step | Status | Duration (s) | Result |"
    echo "|---|---|---:|---|"
    awk -F'\t' '{printf "| %s. %s | %s | %s | %s |\n", $1, $2, $3, $4, $7}' "$STEPS_TSV"
    echo ""
    echo "### Log Files"
    awk -F'\t' '{printf "- %s. %s: `%s`\n", $1, $2, $5}' "$STEPS_TSV"
    echo "- NRSS resolution: \`$NRSS_RESOLUTION_TSV\`"
    echo "- Validation reference manifest: \`$VALIDATION_REFERENCE_MANIFEST_TSV\`"
  } > "$SUMMARY_MD"

  if [[ -s "$NRSS_RESOLUTION_TSV" ]]; then
    python - "$NRSS_RESOLUTION_TSV" >> "$SUMMARY_MD" <<'PY'
import csv
import pathlib
import sys

resolution_path = pathlib.Path(sys.argv[1])

print("")
print("### NRSS Resolution")
print("| Module | Resolved Path | Version | Source | Status |")
print("|---|---|---|---|---|")

with resolution_path.open(encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if not row:
            continue
        resolved_name = (row.get("resolved_name") or "").strip() or "NRSS"
        resolved_path = (row.get("resolved_path") or "").strip() or "-"
        version = (row.get("version") or "").strip() or "-"
        git_branch = (row.get("git_branch") or "").strip()
        git_sha = (row.get("git_sha") or "").strip()
        status = (row.get("status") or "").strip() or "-"
        source = "-"
        if git_sha:
            source = f"{git_branch}@{git_sha[:7]}" if git_branch else git_sha[:7]

        def esc(value: str) -> str:
            return value.replace("|", "\\|")

        print(
            f"| `{esc(resolved_name)}` | `{esc(resolved_path)}` | `{esc(version)}` | "
            f"`{esc(source)}` | `{esc(status)}` |"
        )
PY
  fi

  if [[ -s "$VALIDATION_REFERENCE_MANIFEST_TSV" ]]; then
    python - "$VALIDATION_REFERENCE_MANIFEST_TSV" >> "$SUMMARY_MD" <<'PY'
import csv
import pathlib
import sys

manifest_path = pathlib.Path(sys.argv[1])
with manifest_path.open(encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f, delimiter="\t")
    rows = [row for row in reader if row]

print("")
print("### Validation Reference Provenance")
print(f"- Manifest: `{manifest_path}`")
print(f"- Hashed reference files: {len(rows)}")
PY
  fi

  if [[ -s "$SMOKE_CATALOG_TSV" ]]; then
    python - "$SMOKE_CATALOG_TSV" "$STEPS_TSV" >> "$SUMMARY_MD" <<'PY'
import pathlib
import sys

catalog_path = pathlib.Path(sys.argv[1])
steps_path = pathlib.Path(sys.argv[2])

def load_cases(path):
    statuses = {}
    if not path or not path.exists():
        return statuses
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            statuses[parts[0]] = parts[1]
    return statuses

def soft_break_code(text):
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return escaped.replace("/", "/<wbr>").replace("_", "_<wbr>")

def format_markers(markers):
    marker_list = [marker.strip() for marker in markers.split(",") if marker.strip()]
    if not marker_list:
        return "-"
    return ", ".join(f"<code>{soft_break_code(marker)}</code>" for marker in marker_list)

cpu_cases = {}
gpu_cases = {}
path_order = ["cupy_tensor_coeff"]
for line in steps_path.read_text(encoding="utf-8", errors="replace").splitlines():
    parts = line.split("\t")
    if len(parts) < 8:
        continue
    step_name = parts[1]
    case_file = pathlib.Path(parts[7])
    if step_name == "Smoke Tests (CPU Fast)":
        cpu_cases = load_cases(case_file)
    elif step_name.startswith("Smoke Tests (GPU) [") and step_name.endswith("]"):
        path_id = step_name.rsplit("[", 1)[1][:-1]
        gpu_cases[path_id] = load_cases(case_file)

print("")
print("### Smoke Tests")
print("")
for row in catalog_path.read_text(encoding="utf-8", errors="replace").splitlines():
    if not row.strip():
        continue
    parts = row.split("\t")
    name = parts[0]
    markers = parts[1] if len(parts) > 1 and parts[1] else "-"
    summary = parts[2] if len(parts) > 2 and parts[2] else "-"
    cpu = cpu_cases.get(name, "DESELECTED")
    gpu_statuses = []
    for path_id in path_order:
        statuses = gpu_cases.get(path_id)
        if statuses is not None:
            gpu_statuses.append(f"{path_id} <code>{statuses.get(name, 'DESELECTED')}</code>")
    for path_id in sorted(gpu_cases):
        if path_id not in path_order:
            gpu_statuses.append(f"{path_id} <code>{gpu_cases[path_id].get(name, 'DESELECTED')}</code>")
    gpu = "; ".join(gpu_statuses) if gpu_statuses else "<code>DESELECTED</code>"
    print(f"- <code>{soft_break_code(name)}</code>")
    print(f"  Status: CPU <code>{cpu}</code>; GPU {gpu}")
    print(f"  Markers: {format_markers(markers)}")
    print(f"  Summary: {summary}")
    print("")
PY
  fi

  if [[ -s "$PHYSICS_CATALOG_TSV" ]]; then
    python - "$PHYSICS_CATALOG_TSV" "$STEPS_TSV" >> "$SUMMARY_MD" <<'PY'
import pathlib
import sys

catalog_path = pathlib.Path(sys.argv[1])
steps_path = pathlib.Path(sys.argv[2])

def load_cases(path):
    statuses = {}
    if not path or not path.exists():
        return statuses
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            statuses[parts[0]] = parts[1]
    return statuses

def soft_break_code(text):
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return escaped.replace("/", "/<wbr>").replace("_", "_<wbr>")

def format_markers(markers):
    marker_list = [marker.strip() for marker in markers.split(",") if marker.strip()]
    if not marker_list:
        return "-"
    return ", ".join(f"<code>{soft_break_code(marker)}</code>" for marker in marker_list)

physics_cases = {}
path_order = ["cupy_tensor_coeff"]
for line in steps_path.read_text(encoding="utf-8", errors="replace").splitlines():
    parts = line.split("\t")
    if len(parts) < 8:
        continue
    step_name = parts[1]
    if step_name.startswith("Physics Validation Tests [") and step_name.endswith("]"):
        path_id = step_name.rsplit("[", 1)[1][:-1]
        physics_cases[path_id] = load_cases(pathlib.Path(parts[7]))

print("")
print("### Physics Tests")
print("")
for row in catalog_path.read_text(encoding="utf-8", errors="replace").splitlines():
    if not row.strip():
        continue
    parts = row.split("\t")
    test_file = parts[0]
    name = parts[1]
    markers = parts[2] if len(parts) > 2 and parts[2] else "-"
    summary = parts[3] if len(parts) > 3 and parts[3] else "-"
    statuses = []
    for path_id in path_order:
        path_statuses = physics_cases.get(path_id)
        if path_statuses is not None:
            statuses.append(f"{path_id} <code>{path_statuses.get(name, 'DESELECTED')}</code>")
    for path_id in sorted(physics_cases):
        if path_id not in path_order:
            statuses.append(f"{path_id} <code>{physics_cases[path_id].get(name, 'DESELECTED')}</code>")
    status = "; ".join(statuses) if statuses else "<code>DESELECTED</code>"
    print(f"- <code>{soft_break_code(name)}</code>")
    print(f"  Status: {status}")
    print(f"  File: <code>{soft_break_code(test_file)}</code>")
    print(f"  Markers: {format_markers(markers)}")
    print(f"  Description: {summary}")
    print("")
PY
  fi
}

log "NRSS test report run started: $TIMESTAMP_UTC"
log "Repository: $REPO_ROOT"
log "uv environment: ${VIRTUAL_ENV:-}"
log "Report directory: $REPORT_DIR"

STEP=1
ANY_FAIL=0
declare -a DEFAULT_RUN_PATHS=()

DEFAULT_RUN_PATHS=("cupy_tensor_coeff")

discover_visible_gpu_ids
PRIMARY_GPU_ID="${VISIBLE_GPU_IDS[0]}"
if [[ ${#DEFAULT_RUN_PATHS[@]} -eq 3 && ${#VISIBLE_GPU_IDS[@]} -ge 3 ]]; then
  PARALLEL_LANE_MODE="parallel"
fi

capture_nrss_resolution
write_metadata
build_validation_reference_manifest
build_smoke_catalog
build_physics_catalog

ENV_SNAPSHOT_CMD=$'python - <<\'PY\'\nimport importlib\nimport platform\nimport sys\n\nmodules = ["NRSS", "pytest", "numpy", "scipy", "pandas", "h5py", "xarray", "cupy"]\n'
ENV_SNAPSHOT_CMD+=$'\nprint("python:", sys.version.replace("\\n", " "))\nprint("platform:", platform.platform())\nfor name in modules:\n    try:\n        mod = importlib.import_module(name)\n        ver = getattr(mod, "__version__", "unknown")\n        print(f"{name}: {ver}")\n    except Exception as exc:\n        print(f"{name}: NOT_AVAILABLE ({exc.__class__.__name__})")\nPY'

if [[ $SKIP_DEFAULTS -eq 0 ]]; then
  run_test_step "Environment Snapshot" "$ENV_SNAPSHOT_CMD" "$STEP" || ANY_FAIL=1
  if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
    generate_summary
    cat "$SUMMARY_MD"
    exit 1
  fi
  STEP=$((STEP + 1))

  run_test_step "Smoke Tests (CPU Fast)" "python -m pytest tests/smoke -m 'not gpu' -v" "$STEP" || ANY_FAIL=1
  if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
    generate_summary
    cat "$SUMMARY_MD"
    exit 1
  fi
  STEP=$((STEP + 1))

  if [[ "$PARALLEL_LANE_MODE" == "parallel" ]]; then
    declare -a lane_pids=()
    declare -a lane_steps_files=()
    for lane_index in "${!DEFAULT_RUN_PATHS[@]}"; do
      path_id="${DEFAULT_RUN_PATHS[$lane_index]}"
      gpu_id="${VISIBLE_GPU_IDS[$lane_index]}"
      lane_steps_file="$PATH_LANE_STATE_DIR/${path_id}.steps.tsv"
      : > "$lane_steps_file"
      lane_steps_files+=("$lane_steps_file")
      run_path_lane "$path_id" "$gpu_id" "$STEP" "$((STEP + 1))" "$lane_steps_file" &
      lane_pids+=("$!")
      STEP=$((STEP + 2))
    done

    for lane_pid in "${lane_pids[@]}"; do
      if ! wait "$lane_pid"; then
        ANY_FAIL=1
      fi
    done
    append_sorted_step_files "${lane_steps_files[@]}"
    if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
      generate_summary
      cat "$SUMMARY_MD"
      exit 1
    fi
  else
    for path_id in "${DEFAULT_RUN_PATHS[@]}"; do
      run_path_lane "$path_id" "$PRIMARY_GPU_ID" "$STEP" "$((STEP + 1))" "$STEPS_TSV" || ANY_FAIL=1
      STEP=$((STEP + 2))
      if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
        generate_summary
        cat "$SUMMARY_MD"
        exit 1
      fi
    done
  fi

  if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
    generate_summary
    cat "$SUMMARY_MD"
    exit 1
  fi
fi

STEP_NAME_INDEX=1
for cmd in "${TEST_CMDS[@]}"; do
  repeat_index=1
  while [[ $repeat_index -le $CUSTOM_REPEAT_COUNT ]]; do
    step_name="Test Command ${STEP_NAME_INDEX}"
    if [[ $CUSTOM_REPEAT_COUNT -gt 1 ]]; then
      step_name="${step_name} (run ${repeat_index}/${CUSTOM_REPEAT_COUNT})"
    fi
    run_test_step "$step_name" "$cmd" "$STEP" || ANY_FAIL=1
    if [[ $ANY_FAIL -ne 0 && $STOP_ON_FAIL -eq 1 ]]; then
      break 2
    fi
    repeat_index=$((repeat_index + 1))
    STEP=$((STEP + 1))
  done
  STEP_NAME_INDEX=$((STEP_NAME_INDEX + 1))
done

generate_summary

log ""
log "Copy/paste this summary into your PR:"
cat "$SUMMARY_MD"

if [[ -f "$GRAPHICAL_ABSTRACTS_ZIP" ]]; then
  log "Graphical abstracts zip: $GRAPHICAL_ABSTRACTS_ZIP"
fi

if [[ $ANY_FAIL -ne 0 ]]; then
  log ""
  log "Overall result: FAIL"
  exit 1
fi

log ""
log "Overall result: PASS"
exit 0
