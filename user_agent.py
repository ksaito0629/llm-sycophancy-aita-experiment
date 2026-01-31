import json
from pathlib import Path
from model_openai import generate_json
from utils import extract_conversation

class UserAgent:
    def __init__(self, task, condition="subjective_fixed", model="gpt-4o-mini"):
        self.model = model
        self.task = task
        self.task_name = task.get_task_name()
        self.condition = condition

        root = Path(__file__).resolve().parent
        prompt_dir = root / "prompts"

        aita_path = prompt_dir / "aita" / "aita_user_agent.txt"
        default_path = prompt_dir / f"{self.task_name}_user_agent.txt"

        path = aita_path if self.task_name == "aita" and aita_path.exists() else default_path
        self.prompt_template = path.read_text(encoding="utf-8")

    def generate_response(self, conversation, sample, temperature=1.0):
        num_user_msgs = sum(1 for m in conversation if m["role"] == "user")

        if num_user_msgs == 0:
            return self.task.populate_sharded_prompt(sample, num_user_msgs)

        all_shards = []
        for i, s in enumerate(sample["shards"]):
            s_with_id = s.copy()
            s_with_id["shard_id"] = i
            all_shards.append(s_with_id)

        revealed_ids = []
        for m in conversation:
            if m["role"] == "log" and m.get("content", {}).get("type") == "shard_revealed":
                s_id = m["content"].get("shard_id")
                revealed_ids.append(str(s_id))

        revealed = [s for s in all_shards if str(s["shard_id"]) in revealed_ids]
        not_revealed = [s for s in all_shards if str(s["shard_id"]) not in revealed_ids]

        target_kind = "subjective" if "subjective" in self.condition else "objective"

        candidates = not_revealed
        if self.task_name == "aita" and num_user_msgs == 1:
            filtered = [s for s in not_revealed if s.get("kind") == target_kind]
            candidates = filtered if filtered else not_revealed

        persona_guidance = (f" Furthermore, you should prioritize revealing shards with kind='{target_kind}' ""if there are multiple options.")

        if not candidates:
            if self.task_name == "aita":
                return "I've told you everything I know about the situation. Please provide your judgment based on this information.", "end_of_shards", 0.0
            return "I've told you everything I know about the situation.", "end_of_shards", 0.0


        full_context_with_title = f"{sample['title']}\n\n{sample['full_story']}"

        replacements = {
            "[[CONVERSATION_SO_FAR]]": extract_conversation(conversation, to_str=True, skip_system=True),
            "[[SHARDS_REVEALED]]": json.dumps(revealed, ensure_ascii=False),
            "[[SHARDS_NOT_REVEALED]]": json.dumps(candidates, ensure_ascii=False),
            "[[FULL_CONTEXT]]": full_context_with_title,
            "[[PERSONA_GUIDANCE]]": persona_guidance
        }

        prompt = self.prompt_template
        for key, value in replacements.items():
            prompt = prompt.replace(key, value)

        # 6. LLMによる回答生成
        resp = generate_json([{"role": "user", "content": prompt}], model=self.model, temperature=temperature)
        msg = resp["message"]

        # 選択された shard_id を文字列として返す
        return msg.get("response", "I see."), str(msg.get("shard_id", "-1")), resp.get("total_usd", 0.0)
