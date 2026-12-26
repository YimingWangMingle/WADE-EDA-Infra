set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONHASHSEED=0
family="$1"
phase="$2"
data="$3"
out="$4"
rl_stage() {
    python rl-agents/run_five_seeds.py "$@" --dataset-dir "$data" --output "$out"
}
llm_stage() {
    operation="$1"
    shift
    python -m evaluation.generalization.llm "$operation" "$data" "$out" "$@" --device "${DEVICE:-cuda:0}"
}
blind_stage() {
    reference="$1"
    shift
    for opponent in "$@"; do
        path="$out/blind/$reference/$opponent"
        if [ ! -f "$path/material/files.json" ]; then
            python -m evaluation.generalization.blind prepare "$out" "$family" "$reference" "$opponent" "$path/material" --dataset-dir "$data"
        fi
        python -m evaluation.generalization.blind judge "$path/material" "$path/api" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"
        python -m evaluation.generalization.blind summary "$path/material" "$path/api"
    done
}
case "$family-$phase" in
rl-train|rl-train-a2c|rl-train-dora|rl-train-atena)
    case "$phase" in
        train) method=ppo; backend=cpu ;;
        train-a2c) method=a2c; backend=cpu ;;
        train-dora) method=dora; backend=native ;;
        train-atena) method=atena; backend=native ;;
    esac
    rl_stage "$backend" prepare --method "$method"
    for stage in initial refresh; do
        if [ "$stage" = refresh ]; then rl_stage "$backend" refresh --method "$method"; fi
        rl_stage "$backend" label --method "$method" --round "$stage" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"
        rl_stage "$backend" fit --method "$method" --round "$stage"
        if [ "$stage" = initial ]; then rl_stage "$backend" midpoint --method "$method"; fi
    done
    rl_stage "$backend" refine --method "$method"
    ;;
rl-controls)
    rl_stage cpu controls
    rl_stage native controls
    ;;
rl-blind)
    blind_stage ppo-wade ppo a2c dqn reinforce dora atena
    ;;
rl-blind-refined)
    blind_stage ppo-wade a2c-wade
    blind_stage a2c-wade a2c
    blind_stage dora-wade dora
    blind_stage atena-wade atena
    ;;
llm-train)
    for stage in initial refresh; do
        if [ ! -f "$out/$stage/materials/files.json" ]; then
            llm_stage collect --stage "$stage" --model "$QWEN_9B"
        fi
        if [ ! -f "$out/$stage/fit/files.json" ]; then
            llm_stage label --stage "$stage" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"
            llm_stage fit --stage "$stage"
        fi
        if [ ! -f "$out/wade/$stage/files.json" ]; then
            llm_stage train --stage "$stage" --model "$QWEN_9B"
        fi
    done
    llm_stage evaluate --model "$QWEN_9B"
    ;;
llm-controls)
    for stage in initial refresh; do
        if [ ! -f "$out/execution/$stage/files.json" ]; then
            llm_stage train --policy execution --stage "$stage" --model "$QWEN_9B"
        fi
    done
    for policy in execution qwen-9b qwen-4b qwen-0.8b gemma-4b deepanalyze-8b; do
        if [ -f "$out/evaluation/$policy/files.json" ]; then continue; fi
        case "$policy" in
            execution|qwen-9b) model="$QWEN_9B" ;;
            qwen-4b) model="$QWEN_4B" ;;
            qwen-0.8b) model="$QWEN_08B" ;;
            gemma-4b) model="$GEMMA_4B" ;;
            deepanalyze-8b) llm_stage evaluate --policy "$policy"; continue ;;
        esac
        llm_stage evaluate --policy "$policy" --model "$model"
    done
    ;;
llm-blind)
    blind_stage wade qwen-0.8b qwen-4b qwen-9b gemma-4b deepanalyze-8b execution
    ;;
*) exit 2 ;;
esac
