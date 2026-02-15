"""French text correction module using LanguageTool."""

import logging
import re

from pydantic import BaseModel, Field

try:
    import language_tool_python

    LANGUAGETOOL_AVAILABLE = True
except ImportError:
    LANGUAGETOOL_AVAILABLE = False


class TextCorrectionConfig(BaseModel):
    """Configuration for text correction."""

    model_config = {"frozen": True}

    language: str = Field(
        default="fr", description="Language code for correction (fr for French)"
    )
    remove_hesitations: bool = Field(
        default=True, description="Whether to remove hesitation words"
    )
    apply_grammar: bool = Field(
        default=True, description="Whether to apply grammar corrections"
    )
    apply_spelling: bool = Field(
        default=True, description="Whether to apply spelling corrections"
    )


# French hesitation words and filler phrases
HESITATION_PATTERNS = [
    # Common French hesitation words
    r"\b(euh|eu|hum|hm|ben|bah|beh|bof)\b[,.]?\s*",
    # Filler phrases
    r"\b(du coup|en fait|en gros|en quelque sorte|disons|comment dirais-je)\b[,.]?\s*",
    # Repetition markers
    r"\b(c\'est à dire que|je veux dire|c\'est-à-dire)\b[,.]?\s*",
    # Multiple spaces after removal
    r"\s{2,}",
]


class TextCorrector:
    """
    French text corrector for STT output refinement.

    Applies a correction pipeline:
    1. Remove hesitation words and filler phrases
    2. Fix spelling errors
    3. Fix grammar errors
    4. Clean up punctuation and whitespace
    """

    def __init__(self, config: TextCorrectionConfig | None = None) -> None:
        """
        Initialize the text corrector.

        Args:
            config: Configuration for text correction.
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config or TextCorrectionConfig()

        self._tool = None
        self._hesitation_regex = self._compile_hesitation_patterns()

    def _compile_hesitation_patterns(self) -> re.Pattern:
        """
        Compile combined regex pattern for hesitation words.

        Returns:
            Compiled regex pattern.
        """
        # Combine all patterns with OR
        combined = "|".join(f"({p})" for p in HESITATION_PATTERNS)
        return re.compile(combined, re.IGNORECASE | re.MULTILINE)

    def initialize(self) -> None:
        """
        Initialize the LanguageTool for grammar and spelling checks.

        Raises:
            RuntimeError: If language_tool_python is not available.
        """
        self.logger.info("initialize :: Initializing LanguageTool")

        if not LANGUAGETOOL_AVAILABLE:
            raise RuntimeError(
                "language_tool_python not available. Install with: "
                "uv add language-tool-python"
            )

        try:
            self._tool = language_tool_python.LanguageTool(self.config.language)
            self.logger.info("initialize :: LanguageTool initialized successfully")
        except Exception:
            self.logger.exception("initialize :: Failed to initialize LanguageTool")
            raise

    def is_initialized(self) -> bool:
        """Check if the corrector is initialized and ready."""
        return self._tool is not None

    def correct(self, text: str) -> str:
        """
        Apply the full correction pipeline to text.

        Args:
            text: Input text to correct.

        Returns:
            Corrected text string.
        """
        self.logger.info("correct :: Starting text correction")
        self.logger.debug(f"correct :: Input text: {text}")

        if not text or not text.strip():
            return text

        result = text

        # Step 1: Remove hesitations if enabled
        if self.config.remove_hesitations:
            result = self._remove_hesitations(result)
            self.logger.debug(f"correct :: After hesitation removal: {result}")

        # Step 2: Apply grammar and spelling corrections if enabled
        if (self.config.apply_grammar or self.config.apply_spelling) and self._tool:
            result = self._apply_language_tool(result)
            self.logger.debug(f"correct :: After LanguageTool: {result}")

        # Step 3: Clean up punctuation and whitespace
        result = self._clean_punctuation(result)
        result = self._clean_whitespace(result)

        # Step 4: Capitalize properly
        result = self._capitalize_properly(result)

        self.logger.debug(f"correct :: Final result: {result}")
        self.logger.info("correct :: Text correction completed")

        return result.strip()

    def _remove_hesitations(self, text: str) -> str:
        """
        Remove hesitation words and filler phrases from text.

        Args:
            text: Input text.

        Returns:
            Text with hesitations removed.
        """
        return self._hesitation_regex.sub(" ", text)

    def _apply_language_tool(self, text: str) -> str:
        """
        Apply LanguageTool corrections for grammar and spelling.

        Args:
            text: Input text.

        Returns:
            Corrected text.
        """
        if not self._tool:
            return text

        try:
            # Get matches based on enabled correction types
            matches = self._tool.check(text)

            # Filter matches based on configuration
            filtered_matches = []
            for match in matches:
                category = match.category if hasattr(match, "category") else ""

                # Check if this match type is enabled
                if self.config.apply_spelling and "SPELL" in str(category).upper():
                    filtered_matches.append(match)
                elif self.config.apply_grammar and "GRAM" in str(category).upper():
                    filtered_matches.append(match)
                elif self.config.apply_grammar and self.config.apply_spelling:
                    # Include other types (typo, style, etc.) if both are enabled
                    filtered_matches.append(match)

            # Apply corrections
            corrected = language_tool_python.utils.correct(text, filtered_matches)
            return corrected

        except Exception:
            self.logger.exception("_apply_language_tool :: Correction failed")
            return text

    def _clean_punctuation(self, text: str) -> str:
        """
        Clean up punctuation issues.

        Args:
            text: Input text.

        Returns:
            Text with cleaned punctuation.
        """
        # Remove space before punctuation
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        # Add space after punctuation if missing
        text = re.sub(r"([.,!?;:])([^\s\d.,!?;:\)]|$)", r"\1 \2", text)
        # Remove duplicate punctuation
        text = re.sub(r"([.,!?])\1+", r"\1", text)
        # Fix quotes
        text = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', text)
        return text

    def _clean_whitespace(self, text: str) -> str:
        """
        Clean up whitespace issues.

        Args:
            text: Input text.

        Returns:
            Text with cleaned whitespace.
        """
        # Remove multiple spaces
        text = re.sub(r"[ \t]+", " ", text)
        # Remove spaces at start/end of lines
        text = re.sub(r"^\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s+$", "", text, flags=re.MULTILINE)
        return text.strip()

    def _capitalize_properly(self, text: str) -> str:
        """
        Apply proper capitalization to the text.

        Args:
            text: Input text.

        Returns:
            Properly capitalized text.
        """
        if not text:
            return text

        # Capitalize first letter
        result = text[0].upper() + text[1:] if len(text) > 1 else text.upper()

        # Capitalize after sentence-ending punctuation
        result = re.sub(
            r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), result
        )

        return result

    def close(self) -> None:
        """Close the LanguageTool and release resources."""
        if self._tool:
            try:
                self._tool.close()
            except Exception:
                pass
            self._tool = None
        self.logger.info("close :: Resources released")


def correct_french_text(text: str, corrector: TextCorrector | None = None) -> str:
    """
    Convenience function for quick French text correction.

    Args:
        text: Text to correct.
        corrector: Optional pre-initialized corrector instance.

    Returns:
        Corrected text.
    """
    if corrector is None:
        corrector = TextCorrector()
        corrector.initialize()

    return corrector.correct(text)
