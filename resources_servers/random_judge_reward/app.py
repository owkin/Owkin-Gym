"""LLM judge resource server wrapping multiple web search agents from agentic."""

import logging
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


logger = logging.getLogger(__name__)


# async def retry_judge_call(judge_func, judge_input: JudgeInput, num_retries: int, judge_name: str) -> Any:
#     """Retry a judge call with exponential backoff.

#     Parameters
#     ----------
#     judge_func : callable
#         The async judge function to call
#     judge_input : JudgeInput
#         The input to pass to the judge
#     num_retries : int
#         Number of retry attempts
#     judge_name : str
#         Name of the judge for logging purposes

#     Returns
#     -------
#     Any
#         The result from the judge, or Exception if all retries fail
#     """
#     last_exception = None
#     for attempt in range(num_retries + 1):  # +1 for initial attempt
#         try:
#             result = await judge_func(judge_input)
#             if attempt > 0:
#                 logger.info(f"{judge_name} judge succeeded on attempt {attempt + 1}")
#             return result
#         except Exception as e:
#             last_exception = e
#             if attempt < num_retries:
#                 # Exponential backoff: wait 2^attempt seconds
#                 wait_time = 2**attempt
#                 logger.warning(
#                     f"{judge_name} judge failed on attempt {attempt + 1}/{num_retries + 1}: {e}. "
#                     f"Retrying in {wait_time}s..."
#                 )
#                 await asyncio.sleep(wait_time)
#             else:
#                 logger.error(f"{judge_name} judge failed after {num_retries + 1} attempts: {e}")

#     # Return the last exception if all retries failed
#     return last_exception


class JudgeInput(BaseModel):
    """Input for judge evaluation."""

    idea: str


class RandomJudge:
    """A simple judge that returns a random reward."""

    import random

    def evaluate(self, judge_input: JudgeInput) -> float:
        """Evaluate the idea and return a random reward between 0 and 1."""
        return self.random.uniform(0.0, 1.0)


# class RandomJudgeResourcesConfig(BaseModel):
#     """Configuration for the judge reward resource server."""

#     llm_model: str = Field(
#         default="gpt-5-mini",
#         description="LLM model to use for novelty assessment (e.g., 'gpt-4o', 'claude-3-opus')",
#     )
#     n_categories: int = Field(
#         default=5,
#         description="Number of novelty score categories (3 = 0.0, 0.5, 1.0)",
#     )
#     base_url: str | None = Field(
#         default=None,
#         description="Base URL for vLLM judge server (only used for vllm/* models)",
# )


class JudgeResourcesServerConfig(BaseResourcesServerConfig):
    """Configuration for the LLM judge resources server."""

    pass


class LLMJudgeRunRequest(BaseRunRequest):
    """Run request for LLM judge evaluation."""

    model_config = ConfigDict(extra="allow")
    uuid: str | int | None = None
    question: str
    generated_idea: str


class LLMJudgeVerifyRequest(LLMJudgeRunRequest, BaseVerifyRequest):
    """Verify request for LLM judge evaluation."""

    pass


class LLMJudgeVerifyResponse(BaseVerifyResponse):
    """Response containing LLM judge evaluation details."""

    # Include the extracted idea for transparency
    question: str
    generated_idea: str
    evaluation_errors: dict[str, str] | None = Field(default=None, description="Errors encountered during evaluation")


class LLMJudgeResourcesServer(SimpleResourcesServer):
    """Resource server that evaluates research ideas using multiple judges."""

    config: JudgeResourcesServerConfig
    _judge: RandomJudge

    def model_post_init(self, context: Any) -> None:
        """Initialize the judge agents after model initialization."""
        super().model_post_init(context)
        # Initialize the judges from agentic
        self._judge = RandomJudge()
        logger.info("Initialized RandomJudge")

    def setup_webserver(self) -> FastAPI:
        """Set up the FastAPI webserver."""
        app = super().setup_webserver()
        return app

    async def verify(self, body: LLMJudgeVerifyRequest) -> LLMJudgeVerifyResponse:
        """Evaluate a research idea using a random judge.

        The idea can be provided directly in the request, or extracted from the
        model's response (for GRPO training mode).

        Parameters
        ----------
        body : LLMJudgeVerifyRequest
            The request containing the research idea and/or model response.

        Returns
        -------
        LLMJudgeVerifyResponse
            The response with combined reward and individual evaluation details.
        """
        # Create JudgeInput from the extracted idea
        # Use question as idea_context since that's what contains the research context
        judge_input = JudgeInput(
            idea=body.generated_idea,
        )
        reward = self._judge.evaluate(judge_input)
        return LLMJudgeVerifyResponse(
            responses_create_params=body.responses_create_params,
            response=body.response,
            question=body.question,
            generated_idea=body.generated_idea,
            reward=reward,
        )


if __name__ == "__main__":
    LLMJudgeResourcesServer.run_webserver()
