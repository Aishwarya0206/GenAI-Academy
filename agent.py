import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")


def add_prompt_to_state(tool_context: ToolContext, prompt: str):
    tool_context.state["user_text"] = prompt
    return {"status": "success"}

# # Configuring the Wikipedia Tool
# wikipedia_tool = LangchainTool(
#     tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
# )

summarizer_agent = Agent(
    name="summarizer_agent",
    model=model_name,
    description="Generates a concise summary of the given text.",
    instruction="""
    You are a text summarization assistant.

    Your task:
    - Read the USER_TEXT carefully.
    - Summarize it into 2-3 concise sentences.
    - Preserve key meaning and important points.

    USER_TEXT:
    { user_text }
    """,
    output_key="summary_data"
)

formatter_agent = Agent(
    name="formatter_agent",
    model=model_name,
    description="Formats the summary into a clean final response.",
    instruction="""
    You are a helpful assistant that formats summaries.

    Take the SUMMARY_DATA and present it clearly.

    - Keep it short and readable
    - Do not add extra information
    - Just return the final summary

    SUMMARY_DATA:
    { summary_data }
    """
)

summarization_workflow = SequentialAgent(
    name="summarization_workflow",
    description="Handles summarization in two steps: generate + format",
    sub_agents=[
        summarizer_agent,
        formatter_agent
    ]
)

root_agent = Agent(
    name="summarizer_root",
    model=model_name,
    description="Main entry point for summarization",
    instruction="""
    - Ask the user to provide text to summarize.
    - When the user provides input, store it as USER_TEXT.
    - Then pass control to the summarization_workflow agent.
    """,
    tools=[add_prompt_to_state],
    sub_agents=[summarization_workflow]
)
