import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI
from dotenv import load_dotenv

# ===== Logging =====
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
logger.addHandler(console_handler)

load_dotenv(verbose=True)

# ===== Clients =====
client = AzureOpenAI(
    api_key=os.environ["OPENAI_KEY"],
    azure_endpoint=os.environ["OPENAI_ENDPOINT"],
    api_version="2024-02-01"
)
search = SearchClient(
    os.environ["SEARCH_ENDPOINT"],
    os.environ["SEARCH_INDEX"],
    AzureKeyCredential(os.environ["SEARCH_KEY"])
)


def search_guideline(query: str) -> str:
    """Retrieve relevant guideline snippets for the provided query."""
    vec = client.embeddings.create(
        model=os.environ["EMBED_MODEL"],
        input=query
    ).data[0].embedding

    results = search.search(
        search_text="",
        vector_queries=[{
            "kind": "vector",
            "vector": vec,
            "k_nearest_neighbors": 4,
            "fields": "vector"
        }],
        select=["content"]
    )
    return "\n".join([r["content"] for r in results])


def load_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def parse_checklist(path: Path) -> List[str]:
    """Extract checklist questions while preserving numbering."""
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            q = line.strip()
            if q:
                questions.append(q)
    return questions


def review_checklist(checklist_file: Path, requirements_file: Path) -> None:
    """Execute checklist review using requirements and guideline references."""
    requirements_text = load_file(requirements_file)
    checklist_items = parse_checklist(checklist_file)

    if not checklist_items:
        logger.warning("チェックリストに有効な質問が見つかりませんでした。処理を終了します。")
        return

    guideline_hits = []
    for item in checklist_items:
        guidelines = search_guideline(item).strip()
        if not guidelines:
            guidelines = "※ ベクトル検索では該当するガイドラインが見つかりませんでした。"
        guideline_hits.append(guidelines)

    prompt_sections = [
        "あなたは情報セキュリティ審査の専門家です。以下の資料に基づき、各チェック項目について要件書が社内ガイドラインを満たしているか審査してください。",
        "",
        "【要件書抜粋】",
        requirements_text,
        "",
        "【チェック項目と関連ガイドライン候補】"
    ]

    for idx, item in enumerate(checklist_items, start=1):
        prompt_sections.extend([
            f"### チェック項目{idx}",
            f"質問: {item}",
            "関連ガイドライン候補:",
            guideline_hits[idx - 1],
            ""
        ])

    prompt_sections.append(
        "出力形式（各チェック項目ごと）:\n"
        "- 判定（適合 / 一部適合 / 不適合）\n"
        "- 根拠：要件書の該当箇所を引用し、該当がなければ不足と明記\n"
        "- 参照ガイドライン：関連ルールを要約し、引用\n"
        "- 改善提案：実施すべき対応策や追加調査"
    )

    messages = [
        {
            "role": "system",
            "content": "あなたは銀行システムのセキュリティ審査官です。証跡を示しながら簡潔かつ具体的に回答してください。"
        },
        {
            "role": "user",
            "content": "\n".join(prompt_sections)
        }
    ]

    resp = client.chat.completions.create(
        model=os.environ["CHAT_MODEL"],
        messages=messages
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = Path("review_result") / f"{timestamp}_output.txt"
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(resp.choices[0].message.content)

    logger.info(f"Review result saved to: {filename}")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python 2-review-checklist.py <checklist_file> [requirements_file]")
        return 1

    checklist_file = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        requirements_file = Path(sys.argv[2])
    else:
        requirements_file = Path("dummy-data/0-system_requirements.txt")

    if not checklist_file.exists():
        logger.error(f"Checklist file not found: {checklist_file}")
        return 1
    if not requirements_file.exists():
        logger.error(f"Requirements file not found: {requirements_file}")
        return 1

    review_checklist(checklist_file, requirements_file)
    return 0


if __name__ == "__main__":
    logger.info("Starting security checklist review.")
    sys.exit(main())
