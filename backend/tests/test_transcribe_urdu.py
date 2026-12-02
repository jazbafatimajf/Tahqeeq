"""Unit tests ensuring voice transcription and Prepare & Translate Query output Urdu Perso-Arabic script."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.services.gemini_service import GeminiService, _contains_devanagari


@pytest.mark.asyncio
async def test_audio_transcription_enforces_urdu_script_and_blocks_devanagari(monkeypatch):
    service = GeminiService(Settings(gemini_api_key="stub-key"))
    prompts_seen = []

    async def fake_generate_json(contents, *, temperature=0.1, max_attempts=3):
        prompts_seen.append(contents)
        if len(prompts_seen) == 1:
            # Simulate an upstream model accidentally returning Devanagari
            return {
                "transcript": "क्या विटामिन डी डायबिटीज का खतरा कम करता है",
                "english_query": "Does vitamin D reduce type 2 diabetes risk",
                "detected_language": "ur",
            }
        # Second call from _ensure_urdu_script converts it to Perso-Arabic Urdu
        return {
            "urdu_text": "کیا وٹامن ڈی ذیابیطس کا خطرہ کم کرتا ہے؟"
        }

    monkeypatch.setattr(service, "_generate_json", fake_generate_json)

    res = await service.transcribe_and_translate_query(
        audio_bytes=b"fake-audio-bytes",
        audio_mime_type="audio/webm",
    )

    assert res.input_type == "audio"
    assert res.detected_language == "ur"
    assert not _contains_devanagari(res.transcript)
    assert "وٹامن ڈی" in res.transcript
    assert "NEVER in Hindi Devanagari" in prompts_seen[0][0]
    assert res.english_query == "Does vitamin D reduce type 2 diabetes risk"


@pytest.mark.asyncio
async def test_text_prepare_and_translate_outputs_urdu_script_for_roman_urdu(monkeypatch):
    service = GeminiService(Settings(gemini_api_key="stub-key"))
    prompts_seen = []

    async def fake_generate_json(contents, *, temperature=0.1, max_attempts=3):
        prompts_seen.append(contents)
        return {
            "transcript": "کیا روزانہ پیدل چلنے سے بلڈ پریشر کم ہوتا ہے؟",
            "english_query": "Does daily walking lower blood pressure?",
            "detected_language": "mixed",
        }

    monkeypatch.setattr(service, "_generate_json", fake_generate_json)

    res = await service.transcribe_and_translate_query(
        text="kya rozana walk karne se blood pressure kam hota hai?"
    )

    assert res.input_type == "text"
    assert res.detected_language == "ur"
    assert not _contains_devanagari(res.transcript)
    assert "بلڈ پریشر" in res.transcript
    assert "Urdu Perso-Arabic script" in prompts_seen[0]
    assert res.english_query == "Does daily walking lower blood pressure?"


@pytest.mark.asyncio
async def test_english_query_stays_latin_and_en(monkeypatch):
    service = GeminiService(Settings(gemini_api_key="stub-key"))

    async def fake_generate_json(contents, *, temperature=0.1, max_attempts=3):
        return {
            "transcript": "Intermittent fasting and memory consolidation",
            "english_query": "intermittent fasting memory consolidation",
            "detected_language": "en",
        }

    monkeypatch.setattr(service, "_generate_json", fake_generate_json)

    res = await service.transcribe_and_translate_query(
        text="Intermittent fasting and memory consolidation"
    )
    assert res.detected_language == "en"
    assert res.transcript == "Intermittent fasting and memory consolidation"
