"""
Translation system for multi-language support.

Provides centralized string management for English and French languages.
"""

import logging
from typing import Optional

from papyruslab.core.constants import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES
from papyruslab.i18n import en, fr

logger = logging.getLogger(__name__)

# Language modules
LANGUAGE_MODULES = {
    "en": en,
    "fr": fr,
}


class Translator:
    """
    Manages application translations.

    Provides a simple interface for retrieving translated strings
    and switching between supported languages.
    """

    def __init__(self, language: Optional[str] = None):
        """
        Initialize translator.

        Args:
            language: Initial language code (en, fr). Defaults to system default.
        """
        self.current_language = language or DEFAULT_LANGUAGE

        if self.current_language not in SUPPORTED_LANGUAGES:
            logger.warning(
                f"Language {self.current_language} not supported. "
                f"Falling back to {DEFAULT_LANGUAGE}"
            )
            self.current_language = DEFAULT_LANGUAGE

    def translate(self, key: str, default: Optional[str] = None) -> str:
        """
        Translate a string key to the current language.

        Args:
            key: Translation key (e.g., "app_title")
            default: Fallback string if key not found

        Returns:
            Translated string
        """
        try:
            module = LANGUAGE_MODULES[self.current_language]
            if hasattr(module, "STRINGS") and key in module.STRINGS:
                result = module.STRINGS[key]
                return str(result) if result is not None else (default or key)
        except (KeyError, AttributeError):
            pass

        # Fallback to English
        try:
            english_module = LANGUAGE_MODULES["en"]
            if hasattr(english_module, "STRINGS") and key in english_module.STRINGS:
                result = english_module.STRINGS[key]
                return str(result) if result is not None else (default or key)
        except (KeyError, AttributeError):
            pass

        # Last resort
        return default or key

    def set_language(self, language: str) -> bool:
        """
        Set the current language.

        Args:
            language: Language code (en, fr)

        Returns:
            True if successful
        """
        if language not in SUPPORTED_LANGUAGES:
            logger.error(f"Unsupported language: {language}")
            return False

        self.current_language = language
        logger.info(f"Language changed to: {language}")
        return True

    def get_language(self) -> str:
        """
        Get the current language.

        Returns:
            Current language code
        """
        return self.current_language

    def get_supported_languages(self) -> list[str]:
        """
        Get list of supported languages.

        Returns:
            List of language codes
        """
        return SUPPORTED_LANGUAGES.copy()

    def get_all_strings(self) -> dict[str, str]:
        """
        Get all translation strings for current language.

        Returns:
            Dictionary of all strings
        """
        try:
            module = LANGUAGE_MODULES[self.current_language]
            if hasattr(module, "STRINGS"):
                return dict(module.STRINGS.copy())
        except (KeyError, AttributeError):
            pass

        en_module = LANGUAGE_MODULES["en"]
        return dict(en_module.STRINGS.copy())

    # Convenience method for use in UI
    def _(self, key: str) -> str:
        """
        Shorthand for translate(). Can be used as _("key_name").

        Args:
            key: Translation key

        Returns:
            Translated string
        """
        return self.translate(key)
