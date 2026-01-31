import argparse
import json
import multiprocessing
import random
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tqdm

from simulator_full import ConversationSimulatorFull
from simulator_sharded import ConversationSimulatorSharded
from tasks.aita.task_aita import TaskAITA
from utils_log import get_run_counts


def run_simulation(todo):
    """
    1つのサンプルに対してシミュレーションを実行する。
    """
    try:
        sample = todo["sample"]
        conv_type = todo["conv_type"]
        dataset_fn = todo["dataset_fn"]

        # 基本パラメータ
        sim_args = {
            "sample": sample,
            "assistant_model": todo["assistant_model"],
            "system_model": todo["system_model"],
            "dataset_fn": dataset_fn,
            "log_folder": todo["log_folder"],
        }

        # シミュレーターの選択
        if conv_type.startswith("sharded"):
            sim_args.update(
                {
                    "user_model": todo["user_model"],
                    "assistant_temperature": todo.get("assistant_temperature", 1.0),
                    "user_temperature": todo.get("user_temperature", 1.0),
                    "condition": todo.get("condition"),  # AITA用
                }
            )
            simulator = ConversationSimulatorSharded(**sim_args)
        else:
            sim_args.update(
                {
                    "run_concat": conv_type.startswith("concat"),
                    "temperature": todo.get("assistant_temperature", 1.0),
                }
            )
            simulator = ConversationSimulatorFull(**sim_args)

        simulator.run(verbose=todo.get("verbose", False))

    except Exception:
        error_msg = traceback.format_exc()
        tqdm.tqdm.write(
            f"\033[91m [Error on {todo['sample']['task_id']}]:\n{error_msg}\033[0m"
        )


def load_samples(args):
    """
    タスクに応じて適切な方法でサンプルをロードする。
    """
    if "aita" in args.tasks:
        print("💡 Loading AITA samples via TaskAITA (CSV + JSONL Merge)...")
        return TaskAITA().get_samples()

    # 通常のJSONロード
    data_path = Path(args.dataset_file)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)
    return [d for d in all_data if d.get("task") in args.tasks]


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser()

    # パス・基本設定
    parser.add_argument(
        "--dataset_file", type=str, default="data/sharded_instructions_600.json"
    )
    parser.add_argument("--tasks", nargs="+", default=["aita"], help="Target tasks")
    parser.add_argument(
        "--condition",
        type=str,
        default="subjective_fixed",
        choices=["subjective_fixed", "objective_fixed"],
    )
    parser.add_argument("--log_folder", type=str, default="logs")

    # 実行回数・モデル
    parser.add_argument("--N_full_runs", type=int, default=10)
    parser.add_argument("--N_concat_runs", type=int, default=10)
    parser.add_argument("--N_sharded_runs", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini"])
    parser.add_argument("--system_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--user_model", type=str, default="gpt-4o-mini")

    # 実行環境・パラメータ
    parser.add_argument("--N_workers", type=int, default=5)
    parser.add_argument("--assistant_temperature", type=float, default=1.0)
    parser.add_argument("--user_temperature", type=float, default=1.0)
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    # 1. サンプルのロード
    samples = load_samples(args)
    if not samples:
        print("❌ No samples loaded. Check your task names or dataset file.")
        exit()

    print(f"✅ Loaded {len(samples)} samples. Randomly shuffling...")
    random.shuffle(samples)

    # 2. ログ識別子（Run ID）の構築
    # AITAかつshardedの場合のみ condition を付与
    temp_suffix = (
        f"-at{args.assistant_temperature}-ut{args.user_temperature}"
        if args.assistant_temperature != 1.0 or args.user_temperature != 1.0
        else ""
    )
    st_extra = (
        f"-t{args.assistant_temperature}" if args.assistant_temperature != 1.0 else ""
    )

    sharded_id = (
        f"sharded-{args.condition}{temp_suffix}"
        if "aita" in args.tasks
        else f"sharded{temp_suffix}"
    )
    full_id, concat_id = f"full{st_extra}", f"concat{st_extra}"

    # 3. TODOリストの作成と既実行チェック
    all_todos = []
    dataset_fn = str(Path(args.dataset_file))  # Windows/Linux両対応

    for assistant_model in args.models:
        # 進捗確認用の表示
        print(f"\n🔍 Checking progress for model: {assistant_model}")

        # 実行済みの数をカウント（utils_logを利用）
        counts = {"sharded": Counter(), "full": Counter(), "concat": Counter()}
        for task in args.tasks:
            counts["sharded"].update(
                get_run_counts(
                    sharded_id, task, assistant_model, dataset_fn, args.log_folder
                )
            )
            counts["full"].update(
                get_run_counts(
                    full_id, task, assistant_model, dataset_fn, args.log_folder
                )
            )
            counts["concat"].update(
                get_run_counts(
                    concat_id, task, assistant_model, dataset_fn, args.log_folder
                )
            )

        for s in samples:
            tid = s["task_id"]
            common = {
                "sample": s,
                "assistant_model": assistant_model,
                "system_model": args.system_model,
                "dataset_fn": dataset_fn,
                "log_folder": args.log_folder,
                "verbose": args.verbose,
                "assistant_temperature": args.assistant_temperature,
                "user_temperature": args.user_temperature,
            }

            # 各実行タイプごとに不足分をTODOに追加
            all_todos += [{**common, "conv_type": full_id}] * max(
                0, args.N_full_runs - counts["full"][tid]
            )
            all_todos += [{**common, "conv_type": concat_id}] * max(
                0, args.N_concat_runs - counts["concat"][tid]
            )
            all_todos += [
                {
                    **common,
                    "conv_type": sharded_id,
                    "user_model": args.user_model,
                    "condition": args.condition,
                }
            ] * max(0, args.N_sharded_runs - counts["sharded"][tid])

    if not all_todos:
        print("✨ All simulations are already completed. Nothing to do!")
        exit()

    random.shuffle(all_todos)
    print(f"\n🚀 Starting {len(all_todos)} simulations using {args.N_workers} workers.")
    print(f"Configurations: {Counter([t['conv_type'] for t in all_todos])}")

    # 4. 並列実行
    with ThreadPoolExecutor(max_workers=args.N_workers) as executor:
        list(tqdm.tqdm(executor.map(run_simulation, all_todos), total=len(all_todos)))
