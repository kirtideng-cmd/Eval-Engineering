#The contextual precision metric uses LLM-as-a-judge to measure your RAG pipeline's retriever by evaluating whether nodes in your retrieval_context that are relevant to the given input are ranked higher than irrelevant ones. deepeval's contextual precision metric is a self-explaining LLM-Eval, meaning it outputs a reason for its metric score.
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel
from deepeval import evaluate
from dotenv import load_dotenv

load_dotenv()

input = "What metrics does DeepEval provide?"
retrieval_context = [
    "DeepEval is an open-source LLM evaluation framework. "
    "It provides metrics such as faithfulness, answer relevancy, and correctness.",

    "DeepEval was created by a team of AI researchers. "
    "It is written in Python and supports pytest integration.",

    "Python is a popular programming language used for web development, "
    "data science, and automation."
]

actual_output = "DeepEval provides metrics like faithfulness, answer relevancy, and correctness."
expected_output = "Out of the retrieved context passages, only the first two are relevant to the question.The third context discussing Python as a programming language is unrelated to the user's query about DeepEval metrics, which lowers the overall context precision score."

metric = ContextualPrecisionMetric(
    threshold=0.8,
    model=GeminiModel("gemini-2.5-flash-lite")
)

test_case = LLMTestCase(
    input=input,
    actual_output=actual_output,
    expected_output=expected_output,
    retrieval_context=retrieval_context
)

evaluate(test_cases=[test_case], metrics=[metric])