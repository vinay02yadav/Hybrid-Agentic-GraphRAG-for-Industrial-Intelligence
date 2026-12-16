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
    """Create answer, evidence-review, and extraction model clients."""

    def __init__(
        self,
        model: str,
        prompts_file: str = "prompts.yaml",
        answer_max_tokens: int = 384,
        extraction_max_tokens: int = 1024,
        evidence_review_model: str | None = None,
        evidence_review_max_output_tokens: int = 512,
        model_max_retries: int = 2,
        relationship_max_retries: int = 2,
        relationship_request_timeout_seconds: int = 30,
    ):
        load_dotenv()
        self.yaml_config_reader = yaml_reader.PromptConfigReader(prompts_file)
        self.model = model
        self.evidence_review_model = str(evidence_review_model or model).strip()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Configure it in the local environment.")
        self.llm = ChatGroq(
            model_name=model,
            temperature=0.0,
            api_key=api_key,
            max_retries=max(0, int(model_max_retries)),
            max_tokens=max(128, int(answer_max_tokens)),
        )
        # Separate client configuration prevents an answer completion limit
        # from truncating the larger structured evidence-review response. The
        # reviewer may use the same underlying Groq deployment by design.
        self.evidence_review_llm = ChatGroq(
            model_name=self.evidence_review_model,
            temperature=0.0,
            api_key=api_key,
            max_retries=max(0, int(model_max_retries)),
            max_tokens=max(256, int(evidence_review_max_output_tokens)),
        )
        # Infer variables from the YAML template instead of maintaining a second
        # hand-written list that can silently drift when the prompt changes.
        self.supervisor_prompt = PromptTemplate.from_template(
            self.yaml_config_reader.get_prompt_template("supervisor")
        )
        # Evidence binding is a separate all-claim evidence-review pass. It
        # audits completeness and source support even when citations already exist;
        # it cannot rewrite claim text.
        self.evidence_binding_prompt = PromptTemplate.from_template(
            self.yaml_config_reader.get_prompt_template("evidence_binding")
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
            max_retries=max(0, int(relationship_max_retries)),
            timeout=max(1, int(relationship_request_timeout_seconds)),
            max_tokens=max(256, int(extraction_max_tokens)),
        )
        self.relation_chain = self.relation_prompt | relation_llm | JsonOutputParser()

    def get_agents(self) -> dict[str, Any]:
        return {
            "llm": self.llm,
            "evidence_review_llm": self.evidence_review_llm,
            "answer_model_name": self.model,
            "evidence_review_model_name": self.evidence_review_model,
            "supervisor_prompt": self.supervisor_prompt,
            "evidence_binding_prompt": self.evidence_binding_prompt,
            "relation_chain": self.relation_chain,
        }
