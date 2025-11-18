#!/usr/bin/env python3
"""
Example usage of the Documentation Agent.
This script demonstrates how to use the agent programmatically.
"""

from src.main import DocumentationAgent
from datetime import datetime

def main():
    # Initialize the agent with custom settings
    agent = DocumentationAgent(
        temperature=0.2,          # Lower = more deterministic
        min_score_to_accept=3,    # Minimum score to accept (1-5)
        max_revisions=2           # Maximum revision iterations
    )
    
    # Define your software idea
    idea = """
    ウェブベースのタスク管理システムで、以下の機能を持つ：
    - ユーザー認証とロール管理（管理者、メンバー）
    - プロジェクトとタスクの階層構造
    - リアルタイム通知機能
    - ガントチャートによる可視化
    - モバイルレスポンシブ対応
    - REST APIの提供
    - PostgreSQLデータベース
    - Docker/Kubernetes対応
    """
    
    # Generate unique thread ID
    thread_id = f"task-mgmt-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    print(f"Starting documentation generation...")
    print(f"Thread ID: {thread_id}")
    print("-" * 60)
    
    # Run the agent
    result = agent.run(idea, thread_id=thread_id)
    
    # Save results to files
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)
    
    saved_files = agent.save_result(
        result,
        output_dir="output",
        base_filename=f"task_management_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    
    # Display summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"✅ Generation completed!")
    print(f"📊 Revision count: {result.get('revision_count', 0)}")
    print(f"👥 Personas evaluated: {len(result.get('personas', []))}")
    print(f"📝 References found: {len(result.get('references', []))}")
    print(f"📋 Coding rules: {len(result.get('coding_rules', []))}")
    print(f"\n📁 Output files:")
    for file_type, file_path in saved_files.items():
        print(f"   {file_type}: {file_path}")
    
    # Display evaluation scores
    eval_comments = result.get('eval_comments', [])
    if eval_comments:
        print(f"\n⭐ Evaluation Scores:")
        for comment in eval_comments:
            persona = comment.get('persona', 'Unknown')
            score = comment.get('score', 'N/A')
            print(f"   {persona}: {score}/5")
    
    print("\n🎉 Documentation generation complete!")
    print(f"📖 Read the specification: {saved_files.get('markdown', 'N/A')}")

if __name__ == "__main__":
    main()

