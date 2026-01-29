"""Idea generator agent that generates research ideas and evaluates them using a judge."""

import json
import logging
import re

from fastapi import Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nemo_gym.base_resources_server import (
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef, ResourcesServerRef
from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import raise_for_status


logger = logging.getLogger(__name__)


class SimpleIdeaGeneratorAgentConfig(BaseResponsesAPIAgentConfig):
    """Configuration for the idea generator agent."""

    model_server: ModelServerRef
    random_judge_reward_server: ResourcesServerRef


class SimpleIdeaGeneratorAgentRunRequest(BaseRunRequest):
    """Run request that expects responses_create_params with the idea generator input structure."""

    model_config = ConfigDict(extra="allow")


class SimpleIdeaGeneratorAgentVerifyRequest(BaseVerifyRequest):
    """Verify request for the idea generator agent."""

    model_config = ConfigDict(extra="allow")


class SimpleIdeaGeneratorAgentVerifyResponse(BaseVerifyResponse):
    """Response containing LLM judge evaluation details."""

    # Include the extracted idea for transparency
    question: str
    generated_idea: str | None = Field(default=None, description="Generated idea")


class SimpleIdeaGeneratorAgent(SimpleResponsesAPIAgent):
    """Agent that generates research ideas and evaluates them using random judge."""

    config: SimpleIdeaGeneratorAgentConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        """Generate a research idea."""
        body = body.model_copy(deep=True)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        # Disable tool_choice to avoid requiring vLLM tool calling support
        # Using "none" (string) like structured_outputs example
        body.tool_choice = "none"
        body.tools = []

        # Convert body to dict for the request
        body_dict = body.model_dump(exclude_none=True)

        # Call model server to generate the idea
        model_server_cookies = None
        model_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path="/v1/responses",
            json=body_dict,
            cookies=model_server_cookies,
        )
        await raise_for_status(model_response)
        model_response_json = await model_response.json()
        model_server_cookies = model_response.cookies

        try:
            model_response = NeMoGymResponse.model_validate(model_response_json)
        except ValidationError as e:
            raise RuntimeError(
                f"Received an invalid response from model server: {json.dumps(model_response_json)}"
            ) from e

        # Propagate cookies
        for k, v in model_server_cookies.items():
            response.set_cookie(k, v)

        return model_response

    def _extract_response_text(self, response: NeMoGymResponse) -> str:
        """Extract the JSON text from the response output."""
        assistant_responses = []
        for output_item in response.output:
            if getattr(output_item, "type", None) != "message":
                continue

            content = getattr(output_item, "content", None)
            if isinstance(content, list):
                for content_item in content:
                    if hasattr(content_item, "type") and getattr(content_item, "type", None) == "output_text":
                        if hasattr(content_item, "text"):
                            assistant_responses.append(content_item.text)
            elif isinstance(content, str):
                assistant_responses.append(content)

        response_text = "".join(assistant_responses)
        return response_text.strip()

    def _extract_research_context(self, input_messages: list) -> str:
        r"""Extract research context from the user message in the input.

        The user message now has the format:
        "{research_context}\n\n{guidelines}"
        """
        # Find the user message (should be the second message after the developer/system message)
        for msg in input_messages:
            if isinstance(msg, dict):
                role = msg.get("role")
                content = msg.get("content", "")
            else:
                role = getattr(msg, "role", None)
                content = getattr(msg, "content", "")

            if role == "user":
                # Split content by double newlines to separate context and guidelines
                parts = re.split(r"\n\s*\n", content.strip())
                if parts:
                    research_context = parts[0].strip()
                    return research_context
        raise ValueError("Could not find research context in input messages")

    async def run(
        self, request: Request, body: SimpleIdeaGeneratorAgentRunRequest = Body()
    ) -> SimpleIdeaGeneratorAgentVerifyResponse:
        """Run the agent: generate idea, validate structured output, judge, and verify.

        Expects body.responses_create_params to contain:
        - input: List of messages with developer and user roles
        """
        cookies = request.cookies

        # Step 1: Use the provided responses_create_params as idea generator input
        idea_generator_input = body.responses_create_params

        # Extract research context from the input messages for later use
        # Handle both list and single input, and convert Pydantic models to dicts if needed
        input_list = (
            idea_generator_input.input if isinstance(idea_generator_input.input, list) else [idea_generator_input.input]
        )
        # Convert Pydantic models to dicts for easier processing
        input_messages = []
        for msg in input_list:
            input_messages.append(msg)
        research_context = self._extract_research_context(input_messages)

        # Step 2: Call idea generator API model
        # Disable tool_choice to avoid requiring vLLM tool calling support
        # Using "none" (string) like structured_outputs example
        idea_generator_input.tool_choice = "none"
        idea_generator_input.tools = []
        # Note: text.format.json_schema is now handled by vllm_model_with_format
        idea_generator_dict = idea_generator_input.model_dump(exclude_none=True)

        idea_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path="/v1/responses",
            json=idea_generator_dict,
            cookies=cookies,
        )
        await raise_for_status(idea_response)
        cookies = idea_response.cookies
        idea_response_json = await idea_response.json()

        try:
            idea_response_obj = NeMoGymResponse.model_validate(idea_response_json)
        except ValidationError as e:
            raise RuntimeError(
                f"Received an invalid response from idea generator model: {json.dumps(idea_response_json)}"
            ) from e

        # Step 3: Extract the generated idea
        idea_response_text = self._extract_response_text(idea_response_obj)

        # Step 4: Call judge to evaluate the idea
        judge_verify_request = {
            "responses_create_params": idea_generator_input.model_dump(exclude_none=True),
            "response": idea_response_json,
            "question": research_context,
            "generated_idea": idea_response_text,
        }

        try:
            judge_response = await self.server_client.post(
                server_name=self.config.random_judge_reward_server.name,
                url_path="/verify",
                json=judge_verify_request,
                cookies=cookies,
            )
            await raise_for_status(judge_response)
            cookies = judge_response.cookies
            judge_response_json = await judge_response.json()

            return SimpleIdeaGeneratorAgentVerifyResponse.model_validate(judge_response_json)
        except Exception as e:
            # If judge server call fails, return zero reward with error info
            # This prevents training from failing due to a single rollout error
            logger.error(
                f"Failed to call judge server: {e}. Returning zero reward.",
                exc_info=True,
            )
            return SimpleIdeaGeneratorAgentVerifyResponse(
                responses_create_params=idea_generator_input,
                response=idea_response_obj,
                question=research_context,
                generated_idea=idea_response_text,
                reward=0.0,
            )


if __name__ == "__main__":
    SimpleIdeaGeneratorAgent.run_webserver()
