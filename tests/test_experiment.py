import json

import pytest

from citetrace.experiment import build_experimental_pipeline
from citetrace.llm.base import BaseLLM
from citetrace.paper.parser import PaperChunk
from citetrace.paper.store import JsonPaperStore
from citetrace.tracing import TraceCollector


class FakeLLM(BaseLLM):
    def __init__(self, name, verdict="supported"):
        self.name = name
        self.verdict = verdict

    def complete(self, system, user, *, temperature=0.0):
        if "plan lexical" in system:
            return json.dumps({"queries": ["NVIDIA P100"]})
        if "claim-evidence verifier" in system:
            return json.dumps({"verdict": self.verdict, "confidence": 0.9,
                               "reason": "E1"})
        if "strict JSON" in system:
            return json.dumps({"answer": "8 NVIDIA P100 GPUs [E1].",
                               "sufficient": True, "claims": [
                                   {"text": "8 NVIDIA P100 GPUs were used.",
                                    "evidence_ids": ["E1"]}]})
        return "8 NVIDIA P100 GPUs."


@pytest.mark.parametrize("mode", ["rag", "homogeneous", "cross"])
def test_experiment_modes(tmp_path, mode):
    store = JsonPaperStore(tmp_path)
    store.save("paper", [PaperChunk("p1", "paper", 1,
                                   "We trained with 8 NVIDIA P100 GPUs.")])
    trace = TraceCollector()
    pipeline = build_experimental_pipeline(
        store, {}, mode, FakeLLM("qwen"), FakeLLM("deepseek"),
        FakeLLM("glm", "unsupported"), trace)
    result = pipeline.run("What GPUs were used?", "paper")
    calls = [x for x in trace.snapshot() if x["kind"] == "llm_call"]
    if mode == "rag":
        assert result.workflow == "rag_baseline"
        assert not result.verifications
        assert len(calls) == 1
    else:
        assert len(result.verifications) == 2
        assert len(calls) == 5
        assert {x["agent"] for x in calls} == {
            "retriever_a", "retriever_b", "answerer", "verifier_a", "verifier_b"}
        assert result.abstained == (mode == "cross")
        assert {x["provider"] for x in calls} == (
            {"qwen", "deepseek", "glm"} if mode == "cross" else {"qwen"})
