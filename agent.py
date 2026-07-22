import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

import yaml_reader

YAML_FILE_PATH = "prompts.yaml"


class AgentHelper:
    """
    Builds only the answer-generation chain.
    """

    def __init__(self, model: str):
        load_dotenv()

        self.yaml_config_reader = yaml_reader.YamlConfigReader(YAML_FILE_PATH)

        # 1. Model comes straight from application.yaml (via rag_app.py)
        self.model = model

        # 2. Key comes strictly from .env
        self.api_key = os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add GROQ_API_KEY to your .env file."
            )

    def create_rag_chain(self):
        """
        Input:
            question
            vector_context
            graph_context

        Output:
            generated answer string
        """
        rag_prompt = PromptTemplate(
            template=self.yaml_config_reader.get_prompt_template("rag_chain"),
            input_variables=[
                "question",
                "vector_context",
                "graph_context",
            ],
        )

        # ChatGroq natively replaces your custom GeminiLLM class
        llm = ChatGroq(model_name=self.model, temperature=0.0, api_key=self.api_key)

        return rag_prompt | llm | StrOutputParser()

    def get_agents(self) -> Dict[str, Any]:
        """
        The workflow will receive:
            - rag_chain: Your original custom wrapper pipeline
            - llm: The native LangChain model required for parallel LangGraph orchestration
        """
        # Create the native LangChain chat model needed by the Parallel Agents
        tool_calling_llm = ChatGroq(
            model_name=self.model, temperature=0.0, api_key=self.api_key, max_retries=2
        )

        return {"rag_chain": self.create_rag_chain(), "llm": tool_calling_llm}
