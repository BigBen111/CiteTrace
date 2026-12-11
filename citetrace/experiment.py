from __future__ import annotations

from citetrace.aggregation.conservative import ConservativeAggregator
from citetrace.answer.agent import EvidenceAnswerAgent
from citetrace.pipeline import CiteTracePipeline
from citetrace.retrieval.agent import LLMRetrievalAgent
from citetrace.retrieval.base import BaseRetriever
from citetrace.schemas import FinalResult
from citetrace.tracing import TracingLLM
from citetrace.verification.agent import LLMVerifier


MODES = ("efficient", "rag", "homogeneous", "cross")


class DirectRetriever(BaseRetriever):
    name = "bm25"

    def __init__(self, store):
        self.store = store

    def retrieve(self, question, paper_id):
        results = self.store.search(paper_id, question, top_k=12)
        for item in results:
            item.agent = self.name
        return results


class RagPipeline(CiteTracePipeline):
    """Deliberately coarse generation baseline; no semantic verifier."""

    def __init__(self, store, llm, trace):
        self.store = store
        self.llm = llm
        self.trace_collector = trace

    def run(self, question, paper_id, progress=None):
        def emit(stage, message):
            if progress:
                progress(stage, message)
        emit("direct_retrieval", "BM25 baseline")
        evidence = DirectRetriever(self.store).retrieve(question, paper_id)
        for i, item in enumerate(evidence, 1):
            item.evidence_id = f"E{i}"
            item.validated = self.store.validate_evidence(paper_id, item)
        evidence = [item for item in evidence if item.validated]
        context = "\n\n".join(f"[{e.evidence_id}] {e.text}" for e in evidence)
        emit("answer_generation", "Baseline answer (no verifier)")
        answer = self.llm.complete("Read the supplied passages and answer the question.",
                                   f"Question: {question}\nPassages:\n{context}")
        emit("completed", "Baseline complete; semantic verification not performed")
        return FinalResult(answer=answer, evidences=evidence, verifications=[],
                           workflow="rag_baseline", note="Unverified baseline output.")


def build_experimental_pipeline(store, config, mode, qwen, deepseek, glm, trace):
    if mode == "rag":
        return RagPipeline(store, TracingLLM(qwen, "rag_answerer", trace), trace)
    providers = {"qwen": qwen, "deepseek": deepseek, "glm": glm}
    settings = config or {}
    names = {
        "retriever_a": settings.get("CITETRACE_RETRIEVER_A", "qwen"),
        "retriever_b": settings.get("CITETRACE_RETRIEVER_B", "deepseek"),
        "answerer": settings.get("CITETRACE_ANSWERER", "qwen"),
        "verifier_a": settings.get("CITETRACE_VERIFIER_A", "deepseek"),
        "verifier_b": settings.get("CITETRACE_VERIFIER_B", "glm"),
    }
    if any(name not in providers for name in names.values()):
        raise ValueError("Unknown agent provider")
    if mode == "homogeneous":
        names = dict.fromkeys(names, names["answerer"])
    if mode == "cross" and (names["retriever_a"] == names["retriever_b"]
                             or len({names["answerer"], names["verifier_a"], names["verifier_b"]}) != 3):
        raise ValueError("Cross mode requires diverse retrievers and three distinct answer/check providers")
    def model(role):
        return TracingLLM(providers[names[role]], role, trace)
    return CiteTracePipeline(
        retrievers=[LLMRetrievalAgent(role, model(role), store, trace_collector=trace,
                                      force_planner=True)
                    for role in ("retriever_a", "retriever_b")],
        answer_agent=EvidenceAnswerAgent("answerer", model("answerer")),
        verifiers=[LLMVerifier(role, model(role)) for role in ("verifier_a", "verifier_b")],
        aggregator=ConservativeAggregator(),
        max_workers=int(settings.get("CITETRACE_PIPELINE_MAX_WORKERS", "4")),
        trace_collector=trace,
        # The experiment compares agent workflows, not the deterministic citation shortcut.
        evidence_validator=store.validate_evidence,
        enforce_evidence_links=True,
    )
