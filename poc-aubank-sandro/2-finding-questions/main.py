#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, pathlib, datetime
from openai import AzureOpenAI
from dotenv import load_dotenv
from langfuse import openai
load_dotenv(verbose=True)


def load_text(file_path: str) -> str:
    p = pathlib.Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return p.read_text(encoding="utf-8", errors="ignore").strip()


def make_prompt(text: str) -> str:
    return f"""
You are an experienced requirements review expert with over 10 years of experience in banking and financial systems.
Your task is to carefully read the following requirement document and identify any parts that are ambiguous, unclear, incomplete, or could cause misunderstanding or rework during implementation.

Think like a reviewer in a real requirements meeting. 
Be proactive, critical, and specific. 
Explain *why* each point is ambiguous and *what kind of clarification* should be requested.

Common issues include:
- Missing or unclear parameter definitions (units, ranges, formats)
- Ambiguous timing or conditional logic
- Undefined roles, permissions, or exception handling
- Missing data retention rules or boundary conditions
- Vague terms such as “appropriately processed”, “if necessary”, “as needed”, “assumed to be”

**Output format**:  
Return a JSON array where each item contains these fields **in Japanese**:
- issue: 問題点（日本語で）
- why: なぜそれが曖昧または誤解を招くのか（日本語で）
- page_number: 
- suggestion: どのような確認や補足が必要か（日本語で）

Do not translate the document itself; only write your findings in Japanese.
Be concise and if found, specify exactly issues and the page number.

---
Here is the document content:
---
{text[:8000]}
"""


def call_azure_openai(prompt: str) -> list:
    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )

    model = os.environ["AZURE_OPENAI_DEPLOYMENT"]

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You are an experienced requirements review expert in banking and financial systems."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )

    content = resp.choices[0].message.content
    try:
        data = json.loads(content)

        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            return data.get("issues", [])
    except Exception:
        pass
    return []


def save_results(base_name: str, findings: list):
    out_dir = pathlib.Path("out")
    out_dir.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    json_path = out_dir / f"{base_name}_{ts}.json"
    md_path = out_dir / f"{base_name}_{ts}.md"

    json_path.write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown格式
    md_lines = [
        f"# Found Issues:",
        f"- File: {base_name}",
        f"- Created Date: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- Items: {len(findings)}",
        "",
    ]
    for i, item in enumerate(findings, 1):
        md_lines += [
            f"## {i}. {item.get('issue', '')}",
            f"- Why：{item.get('why', '') or '（未引用）'}",
            f"- Suggestion：{item.get('suggestion', '')}",
            f"- Page: {item.get('page_number', '')}",
            "",
        ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Result：\n- {json_path}\n- {md_path}")


def analyze_requirements(text_path: str):
    text = load_text(text_path)
    prompt = make_prompt(text)
    findings = call_azure_openai(prompt)
    base_name = pathlib.Path(text_path).stem
    save_results(base_name, findings)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python analyze_requirements.py input.txt")
        sys.exit(1)

    analyze_requirements(sys.argv[1])
