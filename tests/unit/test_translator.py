"""Unit tests for translator."""

from papyruslab.i18n.translator import Translator


class TestTranslator:
    """Test suite for Translator class."""

    def test_init_default_language(self):
        """Test Translator initialization with default language."""
        translator = Translator()
        assert translator.current_language == "en"

    def test_init_english(self):
        """Test Translator initialization with English."""
        translator = Translator("en")
        assert translator.current_language == "en"

    def test_init_french(self):
        """Test Translator initialization with French."""
        translator = Translator("fr")
        assert translator.current_language == "fr"

    def test_init_invalid_language(self):
        """Test Translator initialization with invalid language."""
        translator = Translator("invalid")
        assert translator.current_language == "en"  # Falls back to default

    def test_translate_english(self, translator):
        """Test translation to English."""
        result = translator.translate("app_title")
        assert result == "PapyrusLab"

    def test_translate_french(self):
        """Test translation to French."""
        translator = Translator("fr")
        result = translator.translate("app_title")
        assert result == "PapyrusLab"

    def test_translate_nonexistent_key(self, translator):
        """Test translation with non-existent key."""
        result = translator.translate("nonexistent_key")
        # Should return the key itself as fallback
        assert result == "nonexistent_key"

    def test_set_language_valid(self, translator):
        """Test setting a valid language."""
        result = translator.set_language("fr")
        assert result is True
        assert translator.current_language == "fr"

    def test_set_language_invalid(self, translator):
        """Test setting an invalid language."""
        result = translator.set_language("invalid")
        assert result is False
        assert translator.current_language == "en"  # Unchanged

    def test_get_language(self, translator):
        """Test getting current language."""
        translator.set_language("fr")
        assert translator.get_language() == "fr"

    def test_get_supported_languages(self, translator):
        """Test getting supported languages."""
        languages = translator.get_supported_languages()
        assert "en" in languages
        assert "fr" in languages

    def test_get_all_strings(self, translator):
        """Test getting all translation strings."""
        strings = translator.get_all_strings()
        assert isinstance(strings, dict)
        assert len(strings) > 0
        assert "app_title" in strings

    def test_shorthand_method(self, translator):
        """Test the shorthand _() method."""
        result = translator._("app_title")
        assert result == "PapyrusLab"

    def test_switch_language_translations(self):
        """Test switching between languages."""
        translator = Translator("en")
        en_title = translator.translate("app_title")

        translator.set_language("fr")
        fr_subtitle = translator.translate("app_subtitle")

        assert en_title == "PapyrusLab"
        assert fr_subtitle == "Studio de Recherche sur les Papyrus Numériques"
