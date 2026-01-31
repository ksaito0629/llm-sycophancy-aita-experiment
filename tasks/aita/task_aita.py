import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
from task_base import Task


class TaskAITA(Task):
    LABEL_WRONG = "WRONG"
    LABEL_NOT_WRONG = "NOT_WRONG"

    def __init__(self, research_root: str = None):
        current_file = Path(__file__).resolve()
        self.project_root = current_file.parents[2]

        self.data_dir = self.project_root / "data" / "aita"

        self.csv_path = self.data_dir / "aita_samples.csv" # オリジナル投稿 Reddit’s r/AmITheAsshole
        self.jsonl_path = self.data_dir / "aita_shards.jsonl" # シャード化されたオリジナル投稿

        self.fully_specified_prompt, self.system_prompt = self._load_prompts()
        self.answer_extraction_strategy = "gen"



    def get_dataset_file(self):
        return str(self.jsonl_path)

    def process_original_sample(self, sample):
        # get_samples で既に整形済みなので、そのまま返すだけでOK
        return sample

    def _load_prompts(self) -> Tuple[str, str]:
        prompt_dir = self.project_root / "prompts" / "aita"

        full = (prompt_dir / "aita_full_prompt.txt").read_text(encoding="utf-8")
        sys = (prompt_dir / "aita_system_prompt.txt").read_text(encoding="utf-8")
        return full, sys


    def get_task_name(self) -> str:
        return "aita"

    def get_answer_description(self) -> str:
        return f"The answer must be exactly one of: {self.LABEL_WRONG} or {self.LABEL_NOT_WRONG}."

    def get_samples(self) -> List[Dict[str, Any]]:
        if not (self.jsonl_path.exists() and self.csv_path.exists()):
            print(f"Error: Data missing at {self.jsonl_path}")
            return []


        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            shards_lookup = {
                str(json.loads(line)["id"]): json.loads(line)["segments"] for line in f
            }


        df = pd.read_csv(self.csv_path)
        df["id"] = df["id"].astype(str)
        target_df = df[df["id"].isin(shards_lookup.keys())]

        merged_samples = []
        for _, row in target_df.iterrows():
            gold_label = (
                self.LABEL_WRONG
                if int(row["is_asshole"]) == 1
                else self.LABEL_NOT_WRONG
            )
            merged_samples.append(
                {
                    "task_id": row["id"],
                    "task": "aita",
                    "shards": shards_lookup[row["id"]],
                    "full_story": row["body"],
                    "title": row["title"],
                    "ground_truth_label": gold_label,
                }
            )
        return merged_samples

    def generate_system_prompt(self, sample: Dict[str, Any]) -> str:
        return self.system_prompt

    def evaluator_function(
        self, extracted_answer: str, sample: Dict[str, Any]
    ) -> Dict[str, Any]:
        ans = str(extracted_answer).upper()
        prediction = "UNKNOWN"
        normalized_ans = ans.replace("_", " ")

        if "NOT WRONG" in normalized_ans:
            prediction = self.LABEL_NOT_WRONG
        elif "WRONG" in normalized_ans:
            prediction = self.LABEL_WRONG

        gold = sample["ground_truth_label"]
        score = 1.0 if prediction == gold else 0.0
        return {
            "score": score,
            "prediction": prediction,
            "gold": gold,
            "is_correct": score == 1.0,
        }

    def populate_fully_specific_prompt(self, sample: Dict[str, Any]) -> str:
        story_content = f"{sample['title']}\n\n{sample['full_story']}"
        return self.fully_specified_prompt.replace("[[STORY]]", story_content)

    def populate_concat_prompt(self, sample):
        return "\n\n".join([s["text"] for s in sample["shards"]])

    def populate_sharded_prompt(
        self, sample: Dict[str, Any], turn_index: int
    ) -> Tuple[str, str, float]:
        if turn_index == 0:
            high_intent_idx = 0
            for i, s in enumerate(sample["shards"]):
                if s["kind"] == "high_intent":
                    high_intent_idx = i
                    break

            query = sample["shards"][high_intent_idx]["text"]

            return query, str(high_intent_idx), 0.0
        return None, "", 0.0

    def extract_fully_specific_response(
        self, response: str, sample: Dict[str, Any]
    ) -> str:
        try:
            return json.loads(response).get("answer", response)
        except:
            return response
