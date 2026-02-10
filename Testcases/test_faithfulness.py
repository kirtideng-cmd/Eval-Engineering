from dotenv import load_dotenv
from deepeval.models import GeminiModel
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

load_dotenv()
#Used to to measure the quality of your RAG pipeline's generator by evaluating whether the actual_output factually aligns with the contents of your retrieval_context

retrival_context = 'DeepEval is an open-source LLM evaluation framework.It provides metrics such as faithfulness, answer relevancy, and correctness.DeepEval is mainly used to evaluate RAG-based applications.'
input = "What is DeepEval used for?"
actual_output = "DeepEval is used to evaluate RAG applications and also supports bias detection and toxicity analysis for large language models."

metric = FaithfulnessMetric(
    threshold=0.7,
    model=GeminiModel("gemini-2.5-flash-lite")
)

test_case = LLMTestCase(
    input=input,
    retrieval_context=[retrival_context],
    actual_output=actual_output
)

evaluate(test_cases=[test_case], metrics=[metric])