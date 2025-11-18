"""
LangGraph-based Documentation Agent that turns a user software idea
into a specification document. It wires together six components that
correspond 1:1 with the boxes in the provided diagram:

- InputSummarizer
- ReferenceRetriever
- CodingRuleRetriever
- PersonaGenerator
- DocumentGenerator
- Evaluator

A single DocumentationAgent class owns these components as properties
and exposes a simple `.run(idea_text: str)` method.

The agent uses:
- langgraph for orchestration/state machine
- langchain-core/LCEL for LLM calls
- langfuse for observability/tracing of LLM interactions

Requirements (install):
    pip install langgraph langchain-core langchain-openai langfuse pydantic

Environment variables expected:
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_ENDPOINT
    AZURE_OPENAI_API_VERSION       # e.g. 2024-02-15-preview
    AZURE_OPENAI_DEPLOYMENT_NAME
    LANGFUSE_PUBLIC_KEY
    LANGFUSE_SECRET_KEY
    LANGFUSE_HOST            # e.g. https://cloud.langfuse.com (optional if using cloud default)

This file is designed to be drop-in runnable.
"""
from __future__ import annotations

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from typing import List, TypedDict, Literal, Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import re
import logging

from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# LangGraph / LangChain
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import AzureChatOpenAI

# Langfuse for tracing
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler


# -----------------------------
# Utility Functions
# -----------------------------
def extract_json_from_text(text: str) -> Optional[Any]:
    """
    Extract JSON object or array from text using multiple strategies.
    
    Args:
        text: Text that may contain JSON
        
    Returns:
        Parsed JSON object (dict or list) or None if extraction fails
    """
    if not text or not text.strip():
        return None
    
    try:
        # Strategy 1: Try to find JSON array first
        json_match = re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        # Strategy 2: Try to find a single JSON object
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        # Strategy 3: Try to parse entire response as JSON
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        
        # All strategies failed
        return None
        
    except Exception as e:
        logger.warning(f"Unexpected error during JSON extraction: {e}")
        return None


# -----------------------------
# Shared State for the Graph
# -----------------------------
class AgentState(TypedDict, total=False):
    idea_text: str
    summary: str
    references: List[str]
    coding_rules: List[str]
    personas: List[Dict[str, str]]  # {name, role, goal}
    draft_spec: str
    eval_comments: List[Dict[str, str]]  # {persona, comment}
    needs_revision: bool
    final_spec: str
    revision_count: int  # Track number of revisions to prevent infinite loops


# -----------------------------
# Component Classes (1 per box)
# -----------------------------
@dataclass
class InputSummarizer:
    llm: AzureChatOpenAI

    def __call__(self, state: AgentState) -> AgentState:
        try:
            logger.info("InputSummarizer: Summarizing software idea...")
            
            prompt = [
                SystemMessage(content=(
                    "You are a helpful assistant that summarizes software ideas into a concise, actionable brief. "
                    "Keep it under 10 bullet points."
                )),
                HumanMessage(content=f"Idea: {state['idea_text']}")
            ]
            
            # LLM call is automatically tracked by component-specific CallbackHandler
            resp = self.llm.invoke(prompt)
            logger.info("InputSummarizer: Completed")
            return {"summary": resp.content}
        except Exception as e:
            logger.error(f"Error in InputSummarizer: {e}")
            # Fallback: use original idea text as summary
            return {"summary": state.get('idea_text', '')}


# @dataclass
# class ReferenceRetriever:
#     llm: AzureChatOpenAI

#     def __call__(self, state: AgentState) -> AgentState:
#         try:
#             prompt = [
#                 SystemMessage(content=(
#                     "Given a summarized software idea, list relevant technical references (APIs, RFCs, SDKs, libraries, "
#                     "frameworks, standards, prior art). Return 5-10 bullet points with links if known."
#                 )),
#                 HumanMessage(content=state.get("summary", state["idea_text"]))
#             ]
#             resp = self.llm.invoke(prompt)
#             refs = [line.strip("- • ") for line in resp.content.splitlines() if line.strip()]
#             return {"references": refs}
#         except Exception as e:
#             print(f"Error in ReferenceRetriever: {e}")
#             return {"references": []}


# @dataclass
# class CodingRuleRetriever:
#     llm: AzureChatOpenAI

#     def __call__(self, state: AgentState) -> AgentState:
#         try:
#             prompt = [
#                 SystemMessage(content=(
#                     "You are a principal engineer. From the idea and references, propose coding standards and constraints: "
#                     "language choices, style guides, security practices, testing strategy, performance SLAs, "
#                     "observability, and deployment requirements. Keep it as a checklist."
#                 )),
#                 HumanMessage(content=(
#                     f"Idea summary:¥n{state.get('summary', '')}¥n¥n"
#                     f"References:¥n" + "¥n".join(state.get("references", []))
#                 )),
#             ]
#             resp = self.llm.invoke(prompt)
#             rules = [line.strip("- • ") for line in resp.content.splitlines() if line.strip()]
#             return {"coding_rules": rules}
#         except Exception as e:
#             print(f"Error in CodingRuleRetriever: {e}")
#             return {"coding_rules": []}


@dataclass
class PersonaGenerator:
    llm: AzureChatOpenAI

    default_personas = [
        {"name": "End User", "role": "Software user", "goal": "Ensure usability and features meet needs"},
        {"name": "Developer", "role": "Implementing developer", "goal": "Ensure technical feasibility"},
        {"name": "QA Tester", "role": "Quality assurance", "goal": "Ensure testability and quality"}
    ]

    def __call__(self, state: AgentState) -> AgentState:
        try:
            logger.info("PersonaGenerator: Generating evaluation personas...")
            
            # If you want fixed personas, you can also hardcode them. Here we ask the LLM to generate three canonical ones.
            prompt = [
                SystemMessage(content=(
                    "Create 3-5 evaluation personas for reviewing a software requirements spec: "
                    "(1) End-user, (2) Implementing Developer, (3) QA/Test Executor, and optionally others. "
                    "For each, return JSON with fields: name, role, goal."
                )),
                HumanMessage(content=(
                    f"Context summary:¥n{state.get('summary', '')}¥n¥nCoding rules (excerpt):¥n" + "¥n".join(state.get("coding_rules", [])[:10])
                )),
            ]
            
            # LLM call is automatically tracked by component-specific CallbackHandler
            resp = self.llm.invoke(prompt)
            
            # Extract JSON from response
            personas: List[Dict[str, str]] = []
            data = extract_json_from_text(resp.content)
            
            if data is not None:
                # Convert to list format
                if isinstance(data, list):
                    personas = data
                elif isinstance(data, dict):
                    personas = [data]
            
            # If parsing completely failed, provide default personas
            if not personas:
                logger.info("Using default personas (JSON extraction failed)")
                personas = self.default_personas
            
            logger.info(f"PersonaGenerator: Created {len(personas)} personas")
            return {"personas": personas}
        except Exception as e:
            logger.error(f"Error in PersonaGenerator: {e}")
            # Return default personas on error
            return {"personas": self.default_personas}


@dataclass
class DocumentGenerator:
    llm: AzureChatOpenAI

    def __call__(self, state: AgentState) -> AgentState:
        """Generate or revise a specification based on existing feedback."""
        try:
            comments_text = "¥n".join([
                f"- [{c.get('persona')}] {c.get('comment')}" for c in state.get("eval_comments", [])
            ])
            
            # Increment revision count
            revision_count = state.get("revision_count", 0) + 1
            
            prompt = [
                SystemMessage(content=(
                    "You are a senior technical writer. Draft a full software requirements specification (SRS) with sections: "
                    "Overview, Use Cases, Functional Requirements, Non-Functional Requirements, "
                    "System Architecture (text), Data Model (text), API Endpoints, Success Metrics, Risks. "
                    "Write clearly and be specific.")
                ),
                HumanMessage(content=(
                    f"Idea summary:¥n{state.get('summary', state.get('idea_text', ''))}¥n¥n"
                    # f"References (bullets):¥n" + "¥n".join(state.get("references", [])) + "¥n¥n"
                    # f"Coding rules (checklist):¥n" + "¥n".join(state.get("coding_rules", [])) + "¥n¥n"
                    f"Reviewer comments (if any):¥n{comments_text}¥n¥n"
                    f"Produce the complete SRS now."
                )),
            ]
            
            # LLM call is automatically tracked by component-specific CallbackHandler
            logger.info(f"DocumentGenerator: Generating specification (revision {revision_count})...")
            resp = self.llm.invoke(prompt)
            logger.info(f"DocumentGenerator: Specification generated (revision {revision_count})")
            return {"draft_spec": resp.content, "revision_count": revision_count}
        except Exception as e:
            logger.error(f"Error in DocumentGenerator: {e}")
            # Return a minimal spec on error
            return {"draft_spec": f"Error generating specification: {e}¥n¥nOriginal idea: {state.get('idea_text', 'N/A')}"}


@dataclass
class Evaluator:
    llm: AzureChatOpenAI
    min_score_to_accept: int = 3  # out of 5
    max_revisions: int = 2  # Maximum number of revisions to prevent infinite loops

    def __call__(self, state: AgentState) -> AgentState:
        try:
            personas = state.get("personas", [])
            spec = state.get("draft_spec", "")
            comments: List[Dict[str, str]] = []
            needs_revision = False
            revision_count = state.get("revision_count", 0)

            logger.info(f"Evaluator: Evaluating specification with {len(personas)} personas (revision {revision_count})")

            # Check if max revisions reached
            if revision_count >= self.max_revisions:
                logger.info(f"Max revisions ({self.max_revisions}) reached. Accepting current spec.")
                return {"eval_comments": comments, "needs_revision": False, "final_spec": spec}

            if not personas:
                logger.warning("No personas found for evaluation")
                return {"eval_comments": [], "needs_revision": False, "final_spec": spec}

            for idx, p in enumerate(personas):
                try:
                    name = p.get("name", "Reviewer")
                    role = p.get("role", "")
                    goal = p.get("goal", "Evaluate spec for my needs")

                    logger.info(f"  Evaluating from persona: {name} ({idx+1}/{len(personas)})")

                    prompt = [
                        SystemMessage(content=(
                            "You are acting as an evaluation persona. Score the provided SRS from 1-5 (5=excellent) "
                            "and provide concrete improvement comments. Return JSON with fields: score, comment."
                        )),
                        HumanMessage(content=(
                            f"Persona name: {name}¥nRole: {role}¥nGoal: {goal}¥n¥nSRS to review:¥n{spec}"
                        )),
                    ]
                    
                    # LLM call is automatically tracked by component-specific CallbackHandler
                    resp = self.llm.invoke(prompt)

                    # Extract JSON from response
                    score, comment = 3, ""
                    data = extract_json_from_text(resp.content)
                    
                    if data is not None and isinstance(data, dict):
                        # Extract score and comment from JSON
                        score = int(data.get("score", 3))
                        comment = str(data.get("comment", ""))
                    else:
                        # Fallback: Use entire response as comment and try to extract score from text
                        comment = resp.content
                        score_match = re.search(r'(?:score|rating)[\s:]+(\d)', resp.content, re.IGNORECASE)
                        if score_match:
                            score = int(score_match.group(1))
                        else:
                            logger.warning(f"Could not extract JSON or score from response, using default score: {score}")
                    
                    # Ensure score is within valid range (1-5)
                    score = max(1, min(5, score))

                    comments.append({"persona": name, "comment": comment, "score": str(score)})
                    logger.info(f"    Score: {score}/5")
                    if score < self.min_score_to_accept:
                        needs_revision = True
                except Exception as e:
                    logger.error(f"Error evaluating with persona {p.get('name', 'Unknown')}: {e}")
                    # Continue with other personas

            if needs_revision:
                logger.info(f"Evaluator: Needs revision (some scores < {self.min_score_to_accept})")
            else:
                logger.info("Evaluator: All scores acceptable. Specification approved!")
                
            return {"eval_comments": comments, "needs_revision": needs_revision,
                    "final_spec": None if needs_revision else spec}
        except Exception as e:
            logger.error(f"Error in Evaluator: {e}")
            # On error, accept the spec as-is
            return {"eval_comments": [], "needs_revision": False, "final_spec": state.get("draft_spec", "")}


# --------------------------------------
# The owning DocumentationAgent class
# --------------------------------------
class DocumentationAgent:
    def __init__(
        self, 
        temperature: float = 0.2,
        min_score_to_accept: int = 3,
        max_revisions: int = 3
    ):
        """
        Initialize the Documentation Agent.
        
        Args:
            temperature: LLM temperature for generation (0-1)
            min_score_to_accept: Minimum evaluation score (1-5) to accept spec without revision
            max_revisions: Maximum number of revision iterations to prevent infinite loops
        """
        import os
        
        # Validate parameters
        if not 0 <= temperature <= 1:
            raise ValueError("temperature must be between 0 and 1")
        if not 1 <= min_score_to_accept <= 5:
            raise ValueError("min_score_to_accept must be between 1 and 5")
        if max_revisions < 1:
            raise ValueError("max_revisions must be at least 1")
        
        # Init Langfuse (env vars are read automatically)
        self.langfuse = Langfuse()
        self.tracer = LangfuseCallbackHandler()

        # Create component-specific LLM instances with tagged tracers for better tracking
        # This allows each component's LLM calls to be identified in Langfuse
        
        def create_component_llm(component_name: str) -> AzureChatOpenAI:
            """Create an LLM instance with component-specific Langfuse tracking."""
            # Create component-specific tracer
            # Note: tags are set at the trace level, not in CallbackHandler init
            component_tracer = LangfuseCallbackHandler()
            
            return AzureChatOpenAI(
                temperature=temperature,
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
                azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
                callbacks=[component_tracer],
                metadata={"component": component_name},
                tags=[component_name, "documentation-agent"]  # Tags set here instead
            )

        # Components (as properties), 1 class per diagram box with tagged LLMs
        self.input_summarizer = InputSummarizer(create_component_llm("InputSummarizer"))
        # self.reference_retriever = ReferenceRetriever(create_component_llm("ReferenceRetriever"))
        # self.coding_rule_retriever = CodingRuleRetriever(create_component_llm("CodingRuleRetriever"))
        self.persona_generator = PersonaGenerator(create_component_llm("PersonaGenerator"))
        self.document_generator = DocumentGenerator(create_component_llm("DocumentGenerator"))
        self.evaluator = Evaluator(create_component_llm("Evaluator"), min_score_to_accept, max_revisions)

        # Build LangGraph
        self.graph = self._build_graph()

    # Graph wiring mirrors the provided diagram
    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Register nodes
        workflow.add_node("input_summarizer", self.input_summarizer)
        # workflow.add_node("reference_retriever", self.reference_retriever)
        # workflow.add_node("coding_rule_retriever", self.coding_rule_retriever)
        workflow.add_node("persona_generator", self.persona_generator)
        workflow.add_node("document_generator", self.document_generator)
        workflow.add_node("evaluator", self.evaluator)

        # Entry: fan-out pre-generation tasks (parallel execution for efficiency)
        workflow.set_entry_point("input_summarizer")
        #workflow.add_edge("input_summarizer", "reference_retriever")
        # workflow.add_edge("input_summarizer", "coding_rule_retriever")
        workflow.add_edge("input_summarizer", "persona_generator")

        # After all three complete in parallel, go to document generation
        # workflow.add_edge("reference_retriever", "document_generator")
        # workflow.add_edge("coding_rule_retriever", "document_generator")
        workflow.add_edge("persona_generator", "document_generator")

        # Document generation -> Evaluator
        workflow.add_edge("document_generator", "evaluator")

        # Evaluator -> (conditional) loop back to DocumentGenerator or END
        def revision_condition(state: AgentState) -> Literal["revise", "done"]:
            return "revise" if state.get("needs_revision", False) else "done"

        workflow.add_conditional_edges(
            "evaluator",
            revision_condition,
            {
                "revise": "document_generator",
                "done": END,
            },
        )

        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def run(self, idea_text: str, thread_id: str = "default") -> Dict[str, Any]:
        logger.info(f"Starting Documentation Generation Workflow (Thread ID: {thread_id})")
        
        try:
            initial: AgentState = {"idea_text": idea_text, "revision_count": 0}
            config = {"configurable": {"thread_id": thread_id}}
            
            final_state = self.graph.invoke(initial, config)
            
            logger.info(f"Workflow Completed Successfully - Total Revisions: {final_state.get('revision_count', 0)}, Langfuse Session: {thread_id}")
            
            return final_state
        except Exception as e:
            logger.error(f"Error in workflow: {e}", exc_info=True)
            raise
    
    def save_result(
        self, 
        result: Dict[str, Any], 
        output_dir: str = "output",
        base_filename: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Save the generated specification and metadata to files.
        
        Args:
            result: The result dictionary from run()
            output_dir: Directory to save output files (default: "output")
            base_filename: Base name for output files (default: timestamp-based)
            
        Returns:
            Dictionary with paths to created files
        """
        import os
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        if base_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"spec_{timestamp}"
        
        created_files = {}
        
        # 1. Save specification as Markdown
        spec_content = result.get("final_spec", result.get("draft_spec", ""))
        if spec_content:
            md_path = output_path / f"{base_filename}.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(f"# Software Requirements Specification\n\n")
                f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(f"**Revision Count**: {result.get('revision_count', 0)}\n\n")
                f.write("---\n\n")
                f.write(spec_content)
            created_files["markdown"] = str(md_path)
            logger.info(f"Specification saved: {md_path}")
        
        # 2. Save evaluation comments as Markdown
        eval_comments = result.get("eval_comments", [])
        if eval_comments:
            comments_path = output_path / f"{base_filename}_evaluations.md"
            with open(comments_path, "w", encoding="utf-8") as f:
                f.write(f"# Evaluation Comments\n\n")
                f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                for comment in eval_comments:
                    persona = comment.get("persona", "Unknown")
                    score = comment.get("score", "N/A")
                    text = comment.get("comment", "")
                    f.write(f"## {persona} (Score: {score}/5)\n\n")
                    f.write(f"{text}\n\n")
                    f.write("---\n\n")
            created_files["evaluations"] = str(comments_path)
            logger.info(f"Evaluations saved: {comments_path}")
        
        # 3. Save complete result as JSON
        json_path = output_path / f"{base_filename}_complete.json"
        # Create a serializable version of the result
        json_result = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "revision_count": result.get("revision_count", 0),
                "needs_revision": result.get("needs_revision", False),
            },
            "idea_text": result.get("idea_text", ""),
            "summary": result.get("summary", ""),
            "references": result.get("references", []),
            "coding_rules": result.get("coding_rules", []),
            "personas": result.get("personas", []),
            "draft_spec": result.get("draft_spec", ""),
            "final_spec": result.get("final_spec", ""),
            "eval_comments": result.get("eval_comments", []),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_result, f, ensure_ascii=False, indent=2)
        created_files["json"] = str(json_path)
        logger.info(f"Complete data saved: {json_path}")
        
        # 4. Save summary report
        summary_path = output_path / f"{base_filename}_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("SOFTWARE SPECIFICATION GENERATION SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Revision Count: {result.get('revision_count', 0)}\n")
            f.write(f"Final Status: {'✅ Accepted' if not result.get('needs_revision', False) else '⚠️ Needs Revision'}\n")
            f.write(f"Number of Personas: {len(result.get('personas', []))}\n")
            f.write(f"Number of References: {len(result.get('references', []))}\n")
            f.write(f"Number of Coding Rules: {len(result.get('coding_rules', []))}\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("EVALUATION SCORES\n")
            f.write("-" * 60 + "\n")
            for comment in eval_comments:
                persona = comment.get("persona", "Unknown")
                score = comment.get("score", "N/A")
                f.write(f"  {persona}: {score}/5\n")
            
            if result.get("summary"):
                f.write("\n" + "-" * 60 + "\n")
                f.write("IDEA SUMMARY\n")
                f.write("-" * 60 + "\n")
                f.write(result.get("summary", "") + "\n")
        
        created_files["summary"] = str(summary_path)
        logger.info(f"Summary saved: {summary_path}")
        
        return created_files


# -----------------------------
# Example CLI usage
# -----------------------------
if __name__ == "__main__":
    import os, textwrap, sys, argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Documentation Agent - Generate software specification from idea",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          # Use a text file (recommended)
          python src/main.py --file idea.txt
          
          # Direct text input
          python src/main.py --text "A mobile app for tracking expenses"
          
          # Interactive input (multi-line, end with Ctrl+D or Ctrl+Z)
          python src/main.py --interactive
          
          # Use default example
          python src/main.py
        """)
    )
    
    parser.add_argument(
        "--file", "-f",
        type=str,
        help="Path to a text file containing the software idea"
    )
    parser.add_argument(
        "--text", "-t",
        type=str,
        help="Direct text input for the software idea"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Enter idea interactively (multi-line input)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output",
        help="Output directory for generated files (default: output)"
    )
    
    args = parser.parse_args()
    
    # Determine idea source
    idea = None
    
    if args.file:
        # Read from file
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                idea = f.read().strip()
            logger.info(f"Loaded idea from: {args.file}")
            print(f"📄 Loaded idea from: {args.file}\n")
        except FileNotFoundError:
            logger.error(f"File not found: {args.file}")
            print(f"❌ Error: File not found: {args.file}")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            print(f"❌ Error reading file: {e}")
            sys.exit(1)
    
    elif args.text:
        # Direct text input
        idea = args.text.strip()
        logger.info("Using direct text input")
        print(f"📝 Using direct text input\n")
    
    elif args.interactive:
        # Interactive input
        print("📝 Enter your software idea (press Ctrl+D on Unix/Linux/Mac or Ctrl+Z on Windows when done):")
        print("-" * 60)
        try:
            lines = []
            while True:
                try:
                    line = input()
                    lines.append(line)
                except EOFError:
                    break
            idea = "\n".join(lines).strip()
            print("-" * 60)
            if not idea:
                logger.error("No idea provided")
                print("❌ Error: No idea provided")
                sys.exit(1)
            logger.info("Using interactive input")
        except KeyboardInterrupt:
            logger.warning("Cancelled by user")
            print("\n❌ Cancelled by user")
            sys.exit(1)
    
    else:
        # Use default example or environment variable
        idea = os.environ.get(
            "IDEA_TEXT",
            textwrap.dedent(
                """
                A mobile app that helps parents track newborn feeding, diaper changes, and sleep.
                It should have reminders, data visualization, export to CSV, and secure family
                sharing across iOS/Android. Offline-first with sync when online.
                """
            ).strip(),
        )
        logger.info("Using default example idea")
        print(f"ℹ️  Using default example idea (use --help for more options)\n")
    
    if not idea:
        logger.error("No idea provided")
        print("❌ Error: No idea provided")
        sys.exit(1)
    
    # Generate thread ID
    thread_id = f"try-tlanp-genesis-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Display idea summary
    print(f"💡 Software Idea ({len(idea)} characters):")
    print("-" * 60)
    print(idea[:200] + ("..." if len(idea) > 200 else ""))
    print("-" * 60 + "\n")

    # Create agent and run
    agent = DocumentationAgent()
    result = agent.run(idea, thread_id)

    print("¥n=== FINAL STATE ===")
    print(f"Thread ID: {thread_id}")
    print(f"Revision Count: {result.get('revision_count', 0)}")
    print(f"Needs Revision: {result.get('needs_revision', False)}")
    print(f"Number of Personas: {len(result.get('personas', []))}")
    print(f"Number of Evaluation Comments: {len(result.get('eval_comments', []))}")
    print("¥n--- Detailed Output ---")
    for k, v in result.items():
        if k in ['revision_count', 'needs_revision']:  # Skip already displayed
            continue
        if isinstance(v, str) and len(v) > 500:
            print(f"¥n{k}:¥n{v[:500]}...¥n[truncated]¥n")
        elif isinstance(v, list) and k == 'eval_comments':
            print(f"¥n{k}:")
            for comment in v:
                print(f"  - [{comment.get('persona')}] Score: {comment.get('score')}")
                print(f"    {comment.get('comment', '')[:200]}...")
        else:
            print(f"¥n{k}: {v}")
    
    # Save results to files
    output_dir = f"{args.output}/{thread_id}"
    logger.info("Saving results to files...")
    print("¥n=== SAVING RESULTS ===")
    saved_files = agent.save_result(
        result, 
        output_dir=output_dir,
        base_filename=f"spec_{thread_id}"
    )
    
    logger.info(f"All files saved successfully to {output_dir}")
    print(f"¥n🎉 All files saved successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Files created: {len(saved_files)}")
    print(f"\n📖 Main specification file: {saved_files.get('markdown', 'N/A')}")
