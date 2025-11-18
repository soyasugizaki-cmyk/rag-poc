# tlanp-genesis-sandbox

LangGraphベースのドキュメント生成エージェント - ユーザーのソフトウェアアイディアから包括的な仕様書を自動生成します。

## 概要

このプロジェクトは、ソフトウェアアイディアのテキストから、複数のペルソナによる評価とフィードバックループを経て、高品質な要求仕様書（SRS）を生成するAIエージェントシステムです。

### 主な機能

- 📝 **自動要約**: ユーザーのアイディアを簡潔な箇条書きに変換
- 🔍 **技術リファレンス取得**: 関連するAPI、SDK、ライブラリ、標準規格を提案
- 📋 **コーディング規約提案**: 言語選択、スタイルガイド、セキュリティ、テスト戦略を提案
- 👥 **マルチペルソナ評価**: エンドユーザー、開発者、QAテスターの視点で評価
- 🔄 **自動改訂ループ**: 評価に基づいて仕様書を自動改善（無限ループ防止機能付き）
- 📊 **Langfuseトレーシング**: 全てのLLM呼び出しを追跡・分析可能

## アーキテクチャ

```
Input → InputSummarizer → ┬→ ReferenceRetriever ─┐
                          ├→ CodingRuleRetriever ─┼→ DocumentGenerator → Evaluator
                          └→ PersonaGenerator ────┘         ↑                 │
                                                             └─────────────────┘
                                                             (needs_revision時)
```

## セットアップ

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. 環境変数の設定

`.env`ファイルを作成し、以下の環境変数を設定：

```env
# Azure OpenAI
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment_name

# Langfuse (オプション)
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

## 使い方

### 基本的な使用方法

```python
from src.main import DocumentationAgent

# エージェントの初期化
agent = DocumentationAgent(
    temperature=0.2,          # LLMの創造性 (0-1)
    min_score_to_accept=4,    # 受け入れる最小評価スコア (1-5)
    max_revisions=3           # 最大改訂回数
)

# 仕様書の生成
idea = """
モバイルアプリで、親が新生児の授乳、おむつ交換、睡眠を記録できるツール。
リマインダー機能、データの可視化、CSVエクスポート、iOS/Android間の
セキュアな家族共有機能を持つ。オフライン優先で、オンライン時に同期。
"""

result = agent.run(idea, thread_id="session-001")

# 結果をファイルに保存
saved_files = agent.save_result(
    result,
    output_dir="output",
    base_filename="my_spec"
)

# 結果の確認
print(result["final_spec"])
print(f"Saved to: {saved_files['markdown']}")
```

### コマンドラインからの実行

```bash
# 方法1: テキストファイルから読み込む（推奨）
python src/main.py --file idea_example.txt

# 方法2: 直接テキストを指定
python src/main.py --text "モバイル向けの家計簿アプリを作りたい"

# 方法3: インタラクティブ入力（複数行対応）
python src/main.py --interactive
# (入力後、Ctrl+D (Mac/Linux) または Ctrl+Z (Windows) で終了)

# 方法4: デフォルトのサンプルを使用
python src/main.py

# 出力ディレクトリを指定
python src/main.py --file idea.txt --output my_output

# ヘルプを表示
python src/main.py --help
```

#### オプション

- `-f, --file`: アイディアを記載したテキストファイルのパス
- `-t, --text`: アイディアを直接テキストで指定
- `-i, --interactive`: インタラクティブにアイディアを入力
- `-o, --output`: 出力ディレクトリ（デフォルト: `output`）

> 💡 **ヒント**: 
> - 複数行のアイディアには `--file` が最も便利です
> - `idea_example.txt` を参考に、独自のアイディアファイルを作成できます
> - `example_usage.py`を参考にして、プログラムから呼び出すこともできます

## コンポーネント詳細

### InputSummarizer
ユーザーのアイディアを10個以内の箇条書きに要約します。

### ReferenceRetriever
アイディアに関連する技術リファレンス（API、RFC、SDK、ライブラリ等）を5-10個提案します。

### CodingRuleRetriever
プリンシパルエンジニアの視点で、コーディング標準と制約（言語選択、スタイルガイド、セキュリティ、テスト戦略等）をチェックリストとして提案します。

### PersonaGenerator
3-5個の評価ペルソナ（エンドユーザー、実装開発者、QAテスター等）を生成します。

### DocumentGenerator
包括的なSRSを生成します。セクション：
- Overview
- Goals/Non-Goals
- User Personas
- Use Cases
- Functional Requirements
- Non-Functional Requirements
- System Architecture
- Data Model
- API Endpoints
- Success Metrics
- Risks
- Open Questions

### Evaluator
各ペルソナの視点で仕様書を1-5点で評価し、改善コメントを提供します。
スコアが`min_score_to_accept`未満の場合、Document Generatorに差し戻されます。

## 出力ファイル

`save_result()`メソッドは、以下の4つのファイルを生成します：

### 1. 仕様書 (Markdown)
`{base_filename}.md`
- 生成された完全な要求仕様書
- タイムスタンプと改訂回数付き
- 読みやすいMarkdown形式

### 2. 評価コメント (Markdown)
`{base_filename}_evaluations.md`
- 各ペルソナからの評価コメント
- スコア付き（1-5点）
- 改善提案を含む

### 3. 完全データ (JSON)
`{base_filename}_complete.json`
- 全ての生成データを構造化形式で保存
- メタデータ、サマリー、リファレンス、ルール等を含む
- プログラムでの再利用やデータ分析に便利

### 4. サマリーレポート (Text)
`{base_filename}_summary.txt`
- 実行サマリーと統計情報
- 評価スコアの一覧
- アイディアの要約

### 出力例

```
output/
├── spec_try-tlanp-genesis-20251017123456.md
├── spec_try-tlanp-genesis-20251017123456_evaluations.md
├── spec_try-tlanp-genesis-20251017123456_complete.json
└── spec_try-tlanp-genesis-20251017123456_summary.txt
```

## エラーハンドリング

全てのコンポーネントには包括的なエラーハンドリングが実装されており、以下の場合でも動作を継続します：

- LLM APIエラー
- JSON解析エラー
- ネットワークエラー
- ペルソナ生成失敗（デフォルトペルソナにフォールバック）

## 無限ループ防止

`max_revisions`パラメータにより、評価→改訂ループの最大回数を制限しています。
デフォルトは3回で、これを超えると現在の仕様書を最終版として受け入れます。

## トレーシング

### Langfuseによる詳細トラッキング

このシステムは、各コンポーネントからのLLM呼び出しを自動的にトラッキングします。

#### トラッキング機能

- **コンポーネント別追跡**: 各エージェント（InputSummarizer、PersonaGenerator、DocumentGenerator、Evaluator）からのLLM呼び出しが個別に識別可能
- **セッション管理**: thread_idをsession_idとして使用し、ワークフロー全体を追跡
- **タグ付け**: 各コンポーネントに固有のタグが自動付与
  - `InputSummarizer` - アイディアの要約
  - `PersonaGenerator` - 評価ペルソナの生成
  - `DocumentGenerator` - 仕様書の生成/改訂
  - `Evaluator` - 各ペルソナからの評価
- **メタデータ**: 改訂回数、ペルソナ情報などを自動記録

#### Langfuseダッシュボードで確認できる情報

1. **ワークフロー全体のトレース**
   - セッションごとの実行履歴
   - 各コンポーネントの実行順序と時間

2. **コンポーネント別の分析**
   - どのコンポーネントが最も時間を消費しているか
   - どのコンポーネントで最もトークンを使用しているか
   - エラー発生箇所の特定

3. **改訂ループの可視化**
   - DocumentGeneratorとEvaluatorの往復回数
   - 各改訂での評価スコアの変化

4. **コスト分析**
   - コンポーネント別のトークン使用量
   - セッション全体のコスト

#### 使用方法

実行後、Langfuseダッシュボードで以下のように検索できます：

```
# セッションで検索
session_id: "try-tlanp-genesis-20251017123456"

# コンポーネントで検索
tags: "DocumentGenerator"

# ワークフロー全体で検索
tags: "documentation" AND "langgraph"
```

各LLM呼び出しには、呼び出し元のコンポーネント名がタグとして自動付与されるため、どのエージェントがどのリクエストを行ったか一目で分かります。

## ロギング

### ログ出力

アプリケーションは標準的なPython loggingモジュールを使用してログを出力します。

#### ログレベル

- **INFO**: 通常の実行フロー（コンポーネントの開始/完了、ファイル保存など）
- **WARNING**: 警告（JSON解析失敗、ペルソナ取得失敗など）
- **ERROR**: エラー（ファイル読み込み失敗、LLM呼び出し失敗など）

#### ログフォーマット

```
2025-10-17 16:32:12 - __main__ - INFO - InputSummarizer: Summarizing software idea...
2025-10-17 16:32:15 - __main__ - INFO - InputSummarizer: Completed
```

#### ログレベルの変更

環境変数でログレベルを変更できます：

```bash
# DEBUGレベルで詳細なログを表示
export PYTHONLOGLEVEL=DEBUG
python src/main.py --file idea.txt

# WARNINGレベル以上のみ表示
export PYTHONLOGLEVEL=WARNING
python src/main.py --file idea.txt
```

プログラムから使用する場合：

```python
import logging
logging.basicConfig(level=logging.DEBUG)

from src.main import DocumentationAgent
agent = DocumentationAgent()
result = agent.run("your idea")
```

#### ログのファイル出力

ログをファイルに出力したい場合：

```python
import logging

# ファイルとコンソールの両方に出力
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('documentation_agent.log'),
        logging.StreamHandler()
    ]
)
```

#### コンソール出力例

実行中は、ログとユーザー向けメッセージが表示されます：

```
2025-10-17 16:32:10 - __main__ - INFO - Starting Documentation Generation Workflow (Thread ID: try-tlanp-genesis-20251017123456)
2025-10-17 16:32:10 - __main__ - INFO - InputSummarizer: Summarizing software idea...
2025-10-17 16:32:15 - __main__ - INFO - InputSummarizer: Completed
2025-10-17 16:32:15 - __main__ - INFO - PersonaGenerator: Generating evaluation personas...
2025-10-17 16:32:18 - __main__ - INFO - PersonaGenerator: Created 3 personas
2025-10-17 16:32:18 - __main__ - INFO - DocumentGenerator: Generating specification (revision 1)...
2025-10-17 16:32:45 - __main__ - INFO - DocumentGenerator: Specification generated (revision 1)
2025-10-17 16:32:45 - __main__ - INFO - Evaluator: Evaluating specification with 3 personas (revision 1)
2025-10-17 16:32:45 - __main__ - INFO -   Evaluating from persona: End User (1/3)
2025-10-17 16:32:48 - __main__ - INFO -     Score: 3/5
2025-10-17 16:32:48 - __main__ - INFO -   Evaluating from persona: Developer (2/3)
2025-10-17 16:32:51 - __main__ - INFO -     Score: 4/5
2025-10-17 16:32:51 - __main__ - INFO -   Evaluating from persona: QA Tester (3/3)
2025-10-17 16:32:54 - __main__ - INFO -     Score: 3/5
2025-10-17 16:32:54 - __main__ - INFO - Evaluator: Needs revision (some scores < 3)
2025-10-17 16:32:54 - __main__ - INFO - DocumentGenerator: Generating specification (revision 2)...
2025-10-17 16:33:21 - __main__ - INFO - DocumentGenerator: Specification generated (revision 2)
2025-10-17 16:33:21 - __main__ - INFO - Evaluator: Evaluating specification with 3 personas (revision 2)
2025-10-17 16:33:21 - __main__ - INFO -   Evaluating from persona: End User (1/3)
2025-10-17 16:33:24 - __main__ - INFO -     Score: 4/5
2025-10-17 16:33:24 - __main__ - INFO -   Evaluating from persona: Developer (2/3)
2025-10-17 16:33:27 - __main__ - INFO -     Score: 5/5
2025-10-17 16:33:27 - __main__ - INFO -   Evaluating from persona: QA Tester (3/3)
2025-10-17 16:33:30 - __main__ - INFO -     Score: 4/5
2025-10-17 16:33:30 - __main__ - INFO - Evaluator: All scores acceptable. Specification approved!
2025-10-17 16:33:30 - __main__ - INFO - Workflow Completed Successfully - Total Revisions: 2, Langfuse Session: try-tlanp-genesis-20251017123456
```

## ライセンス

MIT