"""
Bloom's Taxonomy Classifier

Classifies questions and learning objectives according to Bloom's Taxonomy:
- 6 Cognitive Levels: Remember, Understand, Apply, Analyze, Evaluate, Create
- 4 Knowledge Types: Factual, Conceptual, Procedural, Metacognitive

Based on: "LLMs meet Bloom's Taxonomy" (COLING 2025) by Huber & Niklaus

"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import re
import httpx


class CognitiveLevel(Enum):
    """
    Bloom's Taxonomy Cognitive Dimensions (Revised, 2001).

    Ordered from lower-order thinking (Remember) to higher-order (Create).
    """
    REMEMBER = "remember"       # Recall facts and basic concepts
    UNDERSTAND = "understand"   # Explain ideas or concepts
    APPLY = "apply"            # Use information in new situations
    ANALYZE = "analyze"        # Draw connections among ideas
    EVALUATE = "evaluate"      # Justify a stand or decision
    CREATE = "create"          # Produce new or original work

    @property
    def order(self) -> int:
        """Return numerical order (1-6) for comparison."""
        order_map = {
            "remember": 1,
            "understand": 2,
            "apply": 3,
            "analyze": 4,
            "evaluate": 5,
            "create": 6
        }
        return order_map[self.value]

    @property
    def description(self) -> str:
        """Return description of this cognitive level."""
        descriptions = {
            "remember": "Recall facts and basic concepts",
            "understand": "Explain ideas or concepts",
            "apply": "Use information in new situations",
            "analyze": "Draw connections among ideas",
            "evaluate": "Justify a stand or decision",
            "create": "Produce new or original work"
        }
        return descriptions[self.value]

    @property
    def action_verbs(self) -> List[str]:
        """Return action verbs associated with this level."""
        verbs = {
            "remember": [
                "define", "list", "recall", "name", "identify", "state",
                "recognize", "retrieve", "match", "locate", "memorize",
                "duplicate", "repeat", "label", "quote"
            ],
            "understand": [
                "explain", "describe", "summarize", "paraphrase", "classify",
                "discuss", "interpret", "compare", "contrast", "distinguish",
                "illustrate", "predict", "translate", "infer"
            ],
            "apply": [
                "apply", "use", "implement", "execute", "solve", "demonstrate",
                "calculate", "compute", "operate", "practice", "employ",
                "modify", "schedule", "sketch"
            ],
            "analyze": [
                "analyze", "differentiate", "organize", "relate", "compare",
                "contrast", "distinguish", "examine", "experiment", "question",
                "test", "deconstruct", "integrate", "attribute"
            ],
            "evaluate": [
                "evaluate", "judge", "assess", "critique", "justify", "defend",
                "argue", "appraise", "select", "support", "value", "recommend",
                "prioritize", "rate", "rank"
            ],
            "create": [
                "create", "design", "construct", "develop", "formulate",
                "build", "invent", "compose", "generate", "plan", "produce",
                "devise", "assemble", "synthesize", "hypothesize"
            ]
        }
        return verbs[self.value]


class KnowledgeType(Enum):
    """
    Bloom's Taxonomy Knowledge Dimensions.
    """
    FACTUAL = "factual"           # Basic facts, terminology, details
    CONCEPTUAL = "conceptual"     # Classifications, theories, models
    PROCEDURAL = "procedural"     # How to do something, methods
    METACOGNITIVE = "metacognitive"  # Self-awareness, learning strategies

    @property
    def description(self) -> str:
        """Return description of this knowledge type."""
        descriptions = {
            "factual": "Basic facts, terminology, and specific details",
            "conceptual": "Classifications, categories, theories, and models",
            "procedural": "How to do something, methods, and algorithms",
            "metacognitive": "Self-awareness of one's own cognition and learning"
        }
        return descriptions[self.value]

    @property
    def indicators(self) -> List[str]:
        """Return phrases that indicate this knowledge type."""
        indicators = {
            "factual": [
                "what is", "define", "name", "when did", "who", "where",
                "list the", "identify", "which", "how many", "what are the"
            ],
            "conceptual": [
                "why", "explain how", "what is the relationship",
                "compare", "contrast", "classify", "categorize",
                "what is the difference", "how does", "describe the theory"
            ],
            "procedural": [
                "how to", "steps to", "procedure for", "method to",
                "calculate", "solve", "implement", "algorithm for",
                "demonstrate how", "show the process"
            ],
            "metacognitive": [
                "reflect on", "evaluate your", "what strategy",
                "how would you approach", "what did you learn",
                "assess your understanding", "monitor your"
            ]
        }
        return indicators[self.value]


@dataclass
class BloomClassification:
    """
    Result of Bloom's Taxonomy classification.

    Attributes:
        cognitive_level: Primary cognitive level
        knowledge_type: Primary knowledge type
        cognitive_confidence: Confidence score (0-1)
        knowledge_confidence: Confidence score (0-1)
        reasoning: Explanation for the classification
        alternative_levels: Other possible cognitive levels
        matched_indicators: Patterns that matched
    """
    cognitive_level: CognitiveLevel
    knowledge_type: KnowledgeType
    cognitive_confidence: float
    knowledge_confidence: float
    reasoning: str = ""
    alternative_levels: List[Tuple[CognitiveLevel, float]] = field(default_factory=list)
    matched_indicators: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return {
            "cognitive_level": self.cognitive_level.value,
            "cognitive_description": self.cognitive_level.description,
            "cognitive_order": self.cognitive_level.order,
            "knowledge_type": self.knowledge_type.value,
            "knowledge_description": self.knowledge_type.description,
            "cognitive_confidence": round(self.cognitive_confidence, 3),
            "knowledge_confidence": round(self.knowledge_confidence, 3),
            "reasoning": self.reasoning,
            "alternative_levels": [
                {"level": lvl.value, "confidence": round(conf, 3)}
                for lvl, conf in self.alternative_levels
            ],
            "matched_indicators": self.matched_indicators
        }


class BloomTaxonomyClassifier:
    """
    Classifier for Bloom's Taxonomy cognitive levels and knowledge types.

    Supports multiple classification methods:
    1. Rule-based: Pattern matching with action verbs and indicators
    2. LLM-based: Using Ollama for nuanced classification
    3. Hybrid: Combination of both for better accuracy

    Based on methodology from "LLMs meet Bloom's Taxonomy" (COLING 2025)
    """

    # Classification prompt template (based on paper's Figure 3)
    CLASSIFICATION_PROMPT = """Your task is to classify tasks into Bloom's Taxonomy. The classes
and their description are provided below:

COGNITIVE LEVELS:
Remember: Recall facts and basic concepts.
[Examples]: define, duplicate, list, memorize, repeat, state

Understand: Explain ideas or concepts.
[Examples]: classify, describe, discuss, explain, identify, locate, recognize, report, select, translate

Apply: Use information in new situations.
[Examples]: execute, implement, solve, use, demonstrate, interpret, operate, schedule, sketch

Analyze: Draw connections among ideas.
[Examples]: differentiate, organize, relate, compare, contrast, distinguish, examine, experiment, question, test

Evaluate: Justify a stand or decision.
[Examples]: appraise, argue, defend, judge, select, support, value, critique, weigh

Create: Produce new or original work.
[Examples]: design, assemble, construct, conjecture, develop, formulate, author, investigate

KNOWLEDGE TYPES:
Factual: Basic elements students must know (terminology, specific details)
Conceptual: Interrelationships among elements (classifications, theories, models)
Procedural: How to do something (methods, techniques, algorithms)
Metacognitive: Awareness of one's own cognition (self-knowledge, cognitive strategies)

Classify the following question/task:
"{question}"

Respond in this exact format:
COGNITIVE_LEVEL: [Remember/Understand/Apply/Analyze/Evaluate/Create]
KNOWLEDGE_TYPE: [Factual/Conceptual/Procedural/Metacognitive]
REASONING: [Brief explanation for your classification]
"""

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        model_name: str = "llama3",
        use_llm: bool = True
    ):
        """
        Initialize the Bloom's Taxonomy classifier.

        Args:
            ollama_base_url: Base URL for Ollama API
            model_name: Model to use for LLM classification
            use_llm: Whether to use LLM for classification
        """
        self.ollama_base_url = ollama_base_url
        self.model_name = model_name
        self.use_llm = use_llm

        # Build pattern dictionaries
        self._build_pattern_dict()

    def _build_pattern_dict(self):
        """Build regex patterns for rule-based classification."""
        self.cognitive_patterns = {}
        for level in CognitiveLevel:
            # Create patterns from action verbs
            verbs = level.action_verbs
            pattern = r'\b(' + '|'.join(verbs) + r')\b'
            self.cognitive_patterns[level] = re.compile(pattern, re.IGNORECASE)

        self.knowledge_patterns = {}
        for ktype in KnowledgeType:
            indicators = ktype.indicators
            pattern = r'(' + '|'.join(re.escape(ind) for ind in indicators) + r')'
            self.knowledge_patterns[ktype] = re.compile(pattern, re.IGNORECASE)

    def classify_rule_based(self, question: str) -> BloomClassification:
        """
        Classify using rule-based pattern matching.

        Args:
            question: The question or task to classify

        Returns:
            BloomClassification result
        """
        question_lower = question.lower()
        matched_indicators = []

        # Score each cognitive level
        cognitive_scores = {}
        for level in CognitiveLevel:
            matches = self.cognitive_patterns[level].findall(question_lower)
            if matches:
                # Weight by number of matches and level order
                score = len(matches) * (1 + 0.1 * level.order)
                cognitive_scores[level] = score
                matched_indicators.extend([f"verb:{m}" for m in matches])

        # Score each knowledge type
        knowledge_scores = {}
        for ktype in KnowledgeType:
            matches = self.knowledge_patterns[ktype].findall(question_lower)
            if matches:
                knowledge_scores[ktype] = len(matches)
                matched_indicators.extend([f"indicator:{m}" for m in matches])

        # Determine best cognitive level
        if cognitive_scores:
            best_cognitive = max(cognitive_scores, key=cognitive_scores.get)
            total_score = sum(cognitive_scores.values())
            cognitive_confidence = cognitive_scores[best_cognitive] / total_score if total_score > 0 else 0.5

            # Get alternative levels
            alternatives = [
                (lvl, score/total_score)
                for lvl, score in sorted(cognitive_scores.items(), key=lambda x: -x[1])
                if lvl != best_cognitive
            ][:2]
        else:
            # Default to Understand if no matches
            best_cognitive = CognitiveLevel.UNDERSTAND
            cognitive_confidence = 0.3
            alternatives = []

        # Determine best knowledge type
        if knowledge_scores:
            best_knowledge = max(knowledge_scores, key=knowledge_scores.get)
            total_k_score = sum(knowledge_scores.values())
            knowledge_confidence = knowledge_scores[best_knowledge] / total_k_score if total_k_score > 0 else 0.5
        else:
            # Default to Conceptual if no matches
            best_knowledge = KnowledgeType.CONCEPTUAL
            knowledge_confidence = 0.3

        return BloomClassification(
            cognitive_level=best_cognitive,
            knowledge_type=best_knowledge,
            cognitive_confidence=min(cognitive_confidence, 0.95),
            knowledge_confidence=min(knowledge_confidence, 0.95),
            reasoning=f"Rule-based: Matched {len(matched_indicators)} indicators",
            alternative_levels=alternatives,
            matched_indicators=matched_indicators
        )

    def classify_llm_based(self, question: str) -> BloomClassification:
        """
        Classify using LLM (Ollama).

        Args:
            question: The question or task to classify

        Returns:
            BloomClassification result
        """
        prompt = self.CLASSIFICATION_PROMPT.format(question=question)

        try:
            response = httpx.post(
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1}  # Low temperature for consistency
                },
                timeout=30.0
            )

            result_text = response.json().get("response", "")

            # Parse the response
            cognitive_level = self._parse_cognitive_level(result_text)
            knowledge_type = self._parse_knowledge_type(result_text)
            reasoning = self._parse_reasoning(result_text)

            return BloomClassification(
                cognitive_level=cognitive_level,
                knowledge_type=knowledge_type,
                cognitive_confidence=0.85,  # Higher confidence for LLM
                knowledge_confidence=0.75,
                reasoning=f"LLM-based: {reasoning}",
                alternative_levels=[],
                matched_indicators=[]
            )

        except Exception as e:
            # Fallback to rule-based if LLM fails
            result = self.classify_rule_based(question)
            result.reasoning = f"LLM failed ({str(e)}), used rule-based fallback"
            result.cognitive_confidence *= 0.8
            result.knowledge_confidence *= 0.8
            return result

    def _parse_cognitive_level(self, text: str) -> CognitiveLevel:
        """Parse cognitive level from LLM response."""
        text_upper = text.upper()
        for level in CognitiveLevel:
            if level.value.upper() in text_upper:
                return level
        return CognitiveLevel.UNDERSTAND  # Default

    def _parse_knowledge_type(self, text: str) -> KnowledgeType:
        """Parse knowledge type from LLM response."""
        text_upper = text.upper()
        for ktype in KnowledgeType:
            if ktype.value.upper() in text_upper:
                return ktype
        return KnowledgeType.CONCEPTUAL  # Default

    def _parse_reasoning(self, text: str) -> str:
        """Parse reasoning from LLM response."""
        if "REASONING:" in text.upper():
            parts = text.upper().split("REASONING:")
            if len(parts) > 1:
                return parts[1].strip()[:200]  # Limit length
        return "Classification based on question structure and content"

    def classify(
        self,
        question: str,
        method: str = "hybrid"
    ) -> BloomClassification:
        """
        Classify a question according to Bloom's Taxonomy.

        Args:
            question: The question or task to classify
            method: Classification method ('rule', 'llm', or 'hybrid')

        Returns:
            BloomClassification result
        """
        if method == "rule":
            return self.classify_rule_based(question)
        elif method == "llm":
            if not self.use_llm:
                return self.classify_rule_based(question)
            return self.classify_llm_based(question)
        else:  # hybrid
            rule_result = self.classify_rule_based(question)

            if not self.use_llm:
                return rule_result

            # Use LLM if rule-based confidence is low
            if rule_result.cognitive_confidence < 0.6:
                llm_result = self.classify_llm_based(question)

                # Combine results
                if llm_result.cognitive_confidence > rule_result.cognitive_confidence:
                    final_result = llm_result
                    final_result.matched_indicators = rule_result.matched_indicators
                    final_result.alternative_levels = rule_result.alternative_levels
                else:
                    final_result = rule_result

                final_result.reasoning = (
                    f"Hybrid: Rule-based ({rule_result.cognitive_level.value}, "
                    f"conf={rule_result.cognitive_confidence:.2f}), "
                    f"LLM ({llm_result.cognitive_level.value}, "
                    f"conf={llm_result.cognitive_confidence:.2f})"
                )
                return final_result

            return rule_result

    def classify_batch(
        self,
        questions: List[str],
        method: str = "hybrid"
    ) -> List[BloomClassification]:
        """
        Classify multiple questions.

        Args:
            questions: List of questions to classify
            method: Classification method

        Returns:
            List of BloomClassification results
        """
        return [self.classify(q, method) for q in questions]

    def get_level_distribution(
        self,
        classifications: List[BloomClassification]
    ) -> Dict[str, int]:
        """
        Get distribution of cognitive levels from classifications.

        Args:
            classifications: List of classification results

        Returns:
            Dictionary with counts per level
        """
        distribution = {level.value: 0 for level in CognitiveLevel}
        for c in classifications:
            distribution[c.cognitive_level.value] += 1
        return distribution

    def get_coverage_analysis(
        self,
        classifications: List[BloomClassification]
    ) -> Dict:
        """
        Analyze coverage of Bloom's Taxonomy levels.

        Similar to analysis in the paper (Section 4.2).

        Args:
            classifications: List of classification results

        Returns:
            Analysis dictionary with gaps identified
        """
        cognitive_dist = self.get_level_distribution(classifications)
        total = len(classifications)

        # Knowledge type distribution
        knowledge_dist = {ktype.value: 0 for ktype in KnowledgeType}
        for c in classifications:
            knowledge_dist[c.knowledge_type.value] += 1

        # Identify gaps
        gaps = {
            "cognitive_gaps": [
                level.value for level in CognitiveLevel
                if cognitive_dist[level.value] == 0
            ],
            "knowledge_gaps": [
                ktype.value for ktype in KnowledgeType
                if knowledge_dist[ktype.value] == 0
            ]
        }

        # Calculate percentages
        cognitive_percentages = {
            level: (count / total * 100) if total > 0 else 0
            for level, count in cognitive_dist.items()
        }
        knowledge_percentages = {
            ktype: (count / total * 100) if total > 0 else 0
            for ktype, count in knowledge_dist.items()
        }

        return {
            "total_classified": total,
            "cognitive_distribution": cognitive_dist,
            "cognitive_percentages": cognitive_percentages,
            "knowledge_distribution": knowledge_dist,
            "knowledge_percentages": knowledge_percentages,
            "gaps": gaps,
            "coverage_score": {
                "cognitive": (6 - len(gaps["cognitive_gaps"])) / 6,
                "knowledge": (4 - len(gaps["knowledge_gaps"])) / 4
            }
        }


# Convenience function for quick classification
def classify_question(
    question: str,
    use_llm: bool = True,
    method: str = "hybrid"
) -> BloomClassification:
    """
    Quick classification of a single question.

    Args:
        question: The question to classify
        use_llm: Whether to use LLM classification
        method: Classification method ('rule', 'llm', or 'hybrid')

    Returns:
        BloomClassification result
    """
    classifier = BloomTaxonomyClassifier(use_llm=use_llm)
    return classifier.classify(question, method)


# Example mapping from paper's 43 tasks
PAPER_TASK_MAPPINGS = {
    # BIG-Bench Hard examples
    "boolean_expressions": (CognitiveLevel.APPLY, KnowledgeType.FACTUAL),
    "causal_judgement": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "date_understanding": (CognitiveLevel.APPLY, KnowledgeType.FACTUAL),
    "disambiguation_qa": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "dyck_languages": (CognitiveLevel.APPLY, KnowledgeType.FACTUAL),
    "formal_fallacies": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "geometric_shapes": (CognitiveLevel.UNDERSTAND, KnowledgeType.FACTUAL),
    "hyperbaton": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "logical_deduction_five_objects": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "logical_deduction_seven_objects": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "logical_deduction_three_objects": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "movie_recommendation": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "multistep_arithmetic_two": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "navigate": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "object_counting": (CognitiveLevel.REMEMBER, KnowledgeType.FACTUAL),
    "penguins_in_a_table": (CognitiveLevel.UNDERSTAND, KnowledgeType.FACTUAL),
    "reasoning_about_colored_objects": (CognitiveLevel.APPLY, KnowledgeType.CONCEPTUAL),
    "ruin_names": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "salient_translation_error_detection": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "snarks": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "sports_understanding": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "temporal_sequences": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "tracking_shuffled_objects_five_objects": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "tracking_shuffled_objects_seven_objects": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "tracking_shuffled_objects_three_objects": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "web_of_lies": (CognitiveLevel.ANALYZE, KnowledgeType.PROCEDURAL),
    "word_sorting": (CognitiveLevel.APPLY, KnowledgeType.FACTUAL),

    # AGIEval examples
    "aqua-rat": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "gaokao-english": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "logiqa-en": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "lsat-ar": (CognitiveLevel.ANALYZE, KnowledgeType.PROCEDURAL),
    "lsat-lr": (CognitiveLevel.ANALYZE, KnowledgeType.FACTUAL),
    "lsat-rc": (CognitiveLevel.ANALYZE, KnowledgeType.CONCEPTUAL),
    "math": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "sat-en": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "sat-math": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),

    # Other benchmarks
    "Winogrande": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "ARC-Challenge": (CognitiveLevel.UNDERSTAND, KnowledgeType.CONCEPTUAL),
    "DROP": (CognitiveLevel.UNDERSTAND, KnowledgeType.FACTUAL),
    "GPQA": (CognitiveLevel.ANALYZE, KnowledgeType.PROCEDURAL),
    "HumanEval": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "GSM8K": (CognitiveLevel.APPLY, KnowledgeType.PROCEDURAL),
    "MATH": (CognitiveLevel.ANALYZE, KnowledgeType.PROCEDURAL),
}
