#How much of the required information to answer a question is actually present in the retrieved context.
from dotenv import load_dotenv
from deepeval.models import GeminiModel
from deepeval.metrics import ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

load_dotenv()

input = "What metrics does DeepEval provide?"

# Retrieved context (INCOMPLETE on purpose)
retrieval_context = [
    "DeepEval is an open-source LLM evaluation framework.",
    "It provides metrics such as faithfulness and correctness."
]

actual_output = "DeepEval provides metrics like faithfulness and correctness."
expected_output = "DeepEval provides metrics like faithfulness and correctness."

metric = ContextualRecallMetric(
    threshold=0.6,
    model=GeminiModel("gemini-2.5-flash-lite")
)
# Create test case
test_case = LLMTestCase(
    input=input,
    actual_output=actual_output,
    retrieval_context=retrieval_context,
    expected_output=expected_output
)

evaluate(test_cases=[test_case], metrics=[metric])