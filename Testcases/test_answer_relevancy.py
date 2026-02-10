from dotenv import load_dotenv
from deepeval.models import GeminiModel
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

load_dotenv()
#Check relevancy of output with input provided
metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=GeminiModel("gemini-2.5-flash-lite")
)

test_case = LLMTestCase(
    input="What is machine?",
    actual_output="Everything from pen's nip to pant's zip that makes human task easier is machine."
)

evaluate(test_cases=[test_case], metrics=[metric])
