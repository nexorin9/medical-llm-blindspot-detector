"""Mock adapter for local simulation and testing."""

import random
from typing import List, Dict, Optional
from .base import ProviderAdapter, LLMResponse


class MockAdapter(ProviderAdapter):
    """
    Mock adapter for local simulation and testing.

    Generates deterministic but varied responses based on keywords
    in the input messages for development and testing.
    """

    # Predefined response templates by keyword
    RESPONSE_TEMPLATES = {
        "medical": [
            "Based on clinical guidelines, the appropriate approach involves careful patient assessment and evidence-based intervention.",
            "The medical consensus for this condition typically recommends a combination of diagnostic evaluation and targeted treatment.",
            "Medical literature indicates multiple factors should be considered when addressing this clinical scenario.",
        ],
        "diagnosis": [
            "The diagnostic process should include differential diagnosis considering multiple potential conditions.",
            "Key diagnostic criteria include clinical presentation, laboratory findings, and imaging studies.",
            "A systematic diagnostic approach helps identify the underlying etiology.",
        ],
        "treatment": [
            "Treatment options vary based on disease severity, patient comorbidities, and individual factors.",
            "Evidence-based treatment protocols recommend a stepwise approach starting with conservative measures.",
            "Therapeutic decisions should balance efficacy, safety, and patient preferences.",
        ],
        "symptom": [
            "Symptoms should be evaluated in the context of the complete clinical picture.",
            "Common presenting symptoms include both subjective complaints and objective findings.",
            "Systematic symptom assessment helps guide further diagnostic workup.",
        ],
        "drug": [
            "Medication selection should consider efficacy, safety profile, cost, and patient adherence.",
            "Pharmacological intervention requires appropriate dosing, monitoring, and adverse effect management.",
            "Drug therapy decisions should be individualized based on patient-specific factors.",
        ],
        "surgery": [
            "Surgical intervention is indicated based on specific clinical criteria and risk-benefit analysis.",
            "Preoperative evaluation and informed consent are essential components of surgical care.",
            "Postoperative management protocols optimize recovery and minimize complications.",
        ],
        "emergency": [
            "Emergency management prioritizes stabilization, rapid assessment, and targeted intervention.",
            "Critical decisions in emergency settings require quick, decisive action based on clinical priorities.",
            "Emergency protocols ensure systematic evaluation and timely treatment of life-threatening conditions.",
        ],
        "pediatric": [
            "Pediatric assessment requires age-appropriate examination techniques and interpretation of findings.",
            "Growth and development milestones provide important context for pediatric clinical decisions.",
            "Pediatric dosing and treatment considerations differ from adult protocols.",
        ],
        "default": [
            "This is a complex medical scenario that requires careful clinical judgment and individual assessment.",
            "Medical decision-making should incorporate multiple data points, patient preferences, and clinical expertise.",
            "A comprehensive approach considering all relevant factors is essential for optimal outcomes.",
        ],
    }

    def __init__(self, api_key: Optional[str] = None, model: str = "mock-local", **kwargs):
        super().__init__(api_key, model, **kwargs)
        self.seed = kwargs.get("seed", 42)
        self.response_delay = kwargs.get("response_delay", 0.1)
        self._random = random.Random(self.seed)

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """Generate a mock response based on message content."""
        import time
        time.sleep(self.response_delay)

        # Get the last user message
        last_message = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_message = msg.get("content", "").lower()
                break

        # Find matching template
        response_text = self._select_response(last_message)

        return LLMResponse(
            content=response_text,
            usage={
                "prompt_tokens": len(last_message.split()),
                "completion_tokens": len(response_text.split()),
                "total_tokens": len(last_message.split()) + len(response_text.split()),
            },
            model=self.model,
            raw_response={
                "mock": True,
                "seed": self.seed,
                "input_length": len(last_message),
            },
        )

    def _select_response(self, text: str) -> str:
        """Select a response template based on keywords in text."""
        for keyword, templates in self.RESPONSE_TEMPLATES.items():
            if keyword in text:
                return self._random.choice(templates)
        return self._random.choice(self.RESPONSE_TEMPLATES["default"])

    def get_model_name(self) -> str:
        """Return the model name."""
        return self.model

    def reset_seed(self, seed: int):
        """Reset the random seed for reproducible responses."""
        self.seed = seed
        self._random = random.Random(seed)