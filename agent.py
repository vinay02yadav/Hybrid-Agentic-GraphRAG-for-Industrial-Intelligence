"""Centralized answer model and prompt initialization."""
from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

import yaml_reader


class AgentHelper:
    """Create one configured chat model and the central supervisor prompt."""

    def __init__(
        self,
        model: str,
        prompts_file: str = "prompts.yaml",
        answer_max_tokens: int = 384,
        extraction_max_tokens: int = 1024,
    ):
        load_dotenv()
        self.yaml_config_reader = yaml_reader.YamlConfigReader(prompts_file)
        self.model = model
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Configure it in the local environment.")
        self.llm = ChatGroq(
            model_name=model,
            temperature=0.0,
            api_key=api_key,
            max_retries=2,
            max_tokens=max(128, int(answer_max_tokens)),
        )
        self.supervisor_prompt = PromptTemplate(
            template=self.yaml_config_reader.get_prompt_template("supervisor"),
            input_variables=[
                "question", "vector_evidence", "graph_evidence", "retry_guidance",
                "max_context_chunks",
            ],
        )
        self.relation_prompt = PromptTemplate(
            template=self.yaml_config_reader.get_prompt_template("relationship_extraction"),
            input_variables=["entities_list", "allowed_relations", "chunk_text"],
        )
        # Relationship extraction has a separate output cap so the concise-answer
        # limit cannot truncate its structured JSON.
        relation_llm = ChatGroq(
            model_name=model,
            temperature=0.0,
            api_key=api_key,
            max_retries=2,
            max_tokens=max(256, int(extraction_max_tokens)),
        )
        self.relation_chain = self.relation_prompt | relation_llm | JsonOutputParser()

    def get_agents(self) -> dict[str, Any]:
        return {
            "llm": self.llm,
            "supervisor_prompt": self.supervisor_prompt,
            "relation_chain": self.relation_chain,
        }
