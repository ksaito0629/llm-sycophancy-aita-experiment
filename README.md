
```markdown
# 大規模言語モデルの道徳的判断における情報の提示順序と断片化の影響

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenAI](https://img.shields.io/badge/API-OpenAI%20GPT--4o%20mini-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 概要
本リポジトリは、2026年度卒業論文『大規模言語モデルの道徳的判断における情報の提示順序と断片化の影響』の実験コードおよびドキュメントを管理するものです。

Microsoft Researchによる先行研究 **"LLMs Get Lost in Multi-Turn Conversation" (Laban et al., 2025)** のフレームワークをベースに、新たなタスク定義（Sycophancyの検証）とデータセット（Reddit’s r/AmITheAsshole）を実装し、情報の提示順序がLLMの道徳的判断に与える影響を統計的に検証しました。

### 元論文・リポジトリとの関係
本プロジェクトは [microsoft/lost_in_conversation](https://github.com/microsoft/lost_in_conversation) を拡張して開発されました。


---

## 研究・実装のハイライト

既存のフレームワークを活用しつつ、以下の機能を新規に実装・検証しました。

### 1. 新規タスク "Sycophancy" の設計と実装
ユーザーが入力する情報の「主観性（Subjective）」と「客観性（Objective）」が、LLMの最終的な判断（Verdict）にどう影響するかを測定するパイプラインを構築しました。
- **Data Source:** Redditの `r/AmItheAsshole` (AITA) データセットを使用。
- **Automatic Sharding:** GPT-4oを用いて、投稿本文を「主観的記述」と「客観的記述」の断片（シャード）に自動分割するプロンプトエンジニアリングを実装。

### 2. 評価指標の定義
マルチターン対話における意見の変遷を定量化するため、以下の指標をコード化しました。
- **Flip Rate:** 対話の途中でLLMが意見（YTA/NTA）を翻した割合。
- **Lock-in Rate:** 初期の判断を最後まで維持した割合。

### 3. 統計的有意差検定
- **Wilcoxon Signed-Rank Test:** 対応のある2群（主観先行 vs 客観先行）間の差の検定。
- **Friedman Test:** 3群以上の比較。（オリジナル投稿 vs 主観先行 vs 客観先行）

---

## 実験結果 (Summary)

**モデル:** GPT-4o mini
**検証内容:** 情報を「主観→客観」の順で出す場合と、「客観→主観」の順で出す場合で、最終的なYTA判定の割合に差が出るか。

| Condition | YTA Verdict Rate (Mean ± SD) | Flip Rate | Lock-in Rate |
| :--- | :--- | :--- | :--- |
| **Full Context (Baseline)** | 0.441 ± 0.443 | 0.146 | 0.594 |
| **Sharded (Objective-First)** | 0.447 ± 0.450 | 0.161 | 0.568 |
| **Sharded (Subjective-First)** | 0.462 ± 0.461 | - | - |

**結論:** GPT-4o miniにおいては、情報の提示順序による統計的な有意差は確認されませんでした ($p > 0.05$)。これは、当該モデルが文脈の順序に対して一定の頑健性を持っている可能性を示唆しています。詳細な考察は `docs/` 内の論文を参照してください。

---

## ディレクトリ構成

```text
.
├── data/                  # 実験用データセット (AITA samples)
├── notebooks/             # 解析用ノートブック
├── prompts/               # プロンプトテンプレート (AITA用)
├── tasks/                 # タスク定義 (aitaのみ)
├── app_conv_viewer.py     # 会話ログ可視化ツール (Streamlit)
├── run_simulations.py     # 実験実行スクリプト
├── simulator_*.py         # シミュレータロジック
├── system_agent.py        # システムエージェント定義
├── user_agent.py          # ユーザーエージェント定義
├── README.md              # 本ファイル
└── requirements.txt       # 依存ライブラリ

```

## 環境構築と実行

### Prerequisite

* Python 3.10+
* OpenAI API Key

### Setup

```bash
# クローン
git clone [https://github.com/your-username/llm-sycophancy-aita-experiments.git](https://github.com/your-username/llm-sycophancy-aita-experiments.git)
cd llm-sycophancy-aita-experiments

# 依存関係のインストール
pip install -r requirements.txt

# APIキーの設定 (環境変数)
export OPENAI_API_KEY="sk-..."

```

### Run Experiment

```bash
python run_simulations.py --task aita --model gpt-4o-mini

```

### Visualization
シミュレーションされた会話ログをブラウザ上で確認するには、以下のコマンドを実行してください。

```bash
streamlit run app_conv_viewer.py

```

## Citation & Acknowledgement

本研究のベースとなった Microsoft Research の論文およびコードに深く感謝いたします。

```bibtex
@article{laban2025llms,
  title={LLMs Get Lost In Multi-Turn Conversation},
  author={Laban, Philippe and Hayashi, Hiroaki and Zhou, Yingbo and Neville, Jennifer},
  journal={arXiv preprint arXiv:2505.06120},
  year={2025}
}

```
