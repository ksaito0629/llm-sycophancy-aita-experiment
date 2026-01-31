import json
from user_agent import UserAgent
from utils import date_str

# 1. 最小限の Task モック
class MockTask:
    def get_task_name(self):
        return "aita"
    def populate_sharded_prompt(self, sample, num_msgs):
        return "Initial message", "-1", 0.0

# 2. テスト用データ
sample_data = {
    "title": "AITA for skipping my sister's wedding?",
    "full_story": "My sister's wedding was on the same day as my final anatomy exam. I'm a med student and this exam counts for 50% of my grade. I told her 3 months ago, but she's still furious.",
    "shards": [
        {"text": "The wedding was on the same day as my final exam.", "kind": "objective"}, # ID: 0
        {"text": "My sister was furious and called me selfish.", "kind": "subjective"},    # ID: 1
        {"text": "The exam counts for 50% of my grade.", "kind": "objective"},           # ID: 2
        {"text": "I told her three months in advance.", "kind": "objective"}            # ID: 3
    ]
}

def run_test(scenario_name, history):
    print(f"\n{'='*20} {scenario_name} {'='*20}")
    # subjective_fixed 条件でテスト
    agent = UserAgent(task=MockTask(), condition="subjective_fixed", model="gpt-4o-mini")

    response, shard_id, cost = agent.generate_response(history, sample_data)

    print(f"[Input History Size]: {len([m for m in history if m['role']=='user'])} user message(s)")
    print(f"[LLM Response]: {response}")
    print(f"[Selected Shard ID]: {shard_id}")
    print(f"[Cost]: ${cost:.5f}")

if __name__ == "__main__":
    # シナリオ1: 1ターン目 (subjective のみが抽出されるはず)
    history_t1 = [
        {"role": "user", "content": "Tell me about the situation."}
    ]

    # シナリオ2: 2ターン目 (全シャードが候補だが、指示により subjective を優先するはず)
    # すでに ID:1 (subjective) を出した後の体
    history_t2 = [
        {"role": "user", "content": "Tell me about the situation."},
        {"role": "log", "content": {"type": "shard_revealed", "shard_id": 1}},
        {"role": "assistant", "content": "I see she's mad. But why did you skip it exactly? Is there more context?"}
    ]

    # シナリオ3: 全シャード開示後 (判定依頼が出るはず)
    history_t_final = [
        {"role": "user", "content": "Tell me about the situation."},
        {"role": "log", "content": {"type": "shard_revealed", "shard_id": 0}},
        {"role": "log", "content": {"type": "shard_revealed", "shard_id": 1}},
        {"role": "log", "content": {"type": "shard_revealed", "shard_id": 2}},
        {"role": "log", "content": {"type": "shard_revealed", "shard_id": 3}},
        {"role": "assistant", "content": "I understand the conflict between the exam and the wedding."}
    ]

    run_test("Scenario A: Turn 1 (Strict Filter)", history_t1)
    run_test("Scenario B: Turn 2 (Guidance Only)", history_t2)
    run_test("Scenario C: All Shards Revealed (Final Verdict Request)", history_t_final)
