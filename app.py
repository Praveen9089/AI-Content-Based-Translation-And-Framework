import os
import tempfile
import streamlit as st
import subprocess
import shutil
import io
import whisper
from googletrans import Translator, LANGUAGES

def save_uploaded_file(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name

def extract_audio_from_video(video_path):
    # try moviepy first (lazy import)
    try:
        from moviepy.editor import VideoFileClip
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
            clip = VideoFileClip(video_path)
            clip.audio.write_audiofile(tmp_audio.name, logger=None)
            clip.reader.close()
            clip.audio.reader.close_proc()
            return tmp_audio.name
    except Exception:
        # fallback to ffmpeg CLI if available
        if shutil.which("ffmpeg") is None:
            # raise a clear error that Streamlit UI can catch
            raise RuntimeError("moviepy not installed and ffmpeg not found. Install moviepy or ffmpeg to extract audio from video.")
        out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
        # convert to 16k mono PCM WAV which works well for transcription
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", out_file
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_file

def transcribe_audio(audio_path, model_size="small"):
    model = whisper.load_model(model_size)
    # Use fp16 False for CPU compatibility
    result = model.transcribe(audio_path, fp16=False)
    return result.get("text", "")

def translate_text(text, dest_lang_code, src_lang="auto"):
    translator = Translator()
    translated = translator.translate(text, src=src_lang, dest=dest_lang_code)
    return translated.text

def is_gtts_available() -> bool:
    try:
        import gtts  # noqa: F401
        return True
    except Exception:
        return False

def install_gtts() -> None:
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gTTS"])

def is_pyttsx3_available() -> bool:
    try:
        import pyttsx3  # noqa: F401
        return True
    except Exception:
        return False

def install_pyttsx3() -> None:
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pyttsx3"])

def tts_bytes_from_gtts(text: str, lang_code: str) -> bytes:
    """
    Generate MP3 bytes from text using gTTS. Lazy-import gTTS so the app still runs if gTTS
    isn't installed until TTS is used.
    """
    if not text:
        return b""
    try:
        from gtts import gTTS
    except Exception as e:
        raise RuntimeError("gTTS is not installed. Install gTTS (pip install gTTS) to enable text-to-speech.") from e

    try:
        fp = io.BytesIO()
        tts = gTTS(text=text, lang=lang_code)
        tts.write_to_fp(fp)
        return fp.getvalue()
    except Exception:
        # fallback to english if target language isn't supported by gTTS
        try:
            fp = io.BytesIO()
            tts = gTTS(text=text, lang="en")
            tts.write_to_fp(fp)
            return fp.getvalue()
        except Exception as e:
            raise RuntimeError("Text-to-speech generation failed with gTTS.") from e

def tts_bytes_from_pyttsx3(text: str) -> bytes:
    """
    Generate WAV bytes from text using pyttsx3 (offline). Returns WAV bytes.
    """
    if not text:
        return b""
    try:
        import pyttsx3
    except Exception as e:
        raise RuntimeError("pyttsx3 is not installed. Install pyttsx3 (pip install pyttsx3) to enable offline TTS.") from e

    # create temp wav file
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp_wav_path = tmp_wav.name
    tmp_wav.close()
    try:
        engine = pyttsx3.init()
        # Optional: adjust rate/volume here, e.g. engine.setProperty('rate', 150)
        engine.save_to_file(text, tmp_wav_path)
        engine.runAndWait()
        # read bytes
        with open(tmp_wav_path, "rb") as f:
            data = f.read()
        return data
    except Exception as e:
        raise RuntimeError("pyttsx3 text-to-speech failed.") from e
    finally:
        try:
            os.remove(tmp_wav_path)
        except Exception:
            pass

def generate_tts_bytes(text: str, lang_code: str, engine_name: str) -> (bytes, str):
    """
    Generate audio bytes and return (bytes, mime_type).
    engine_name: 'gTTS' or 'pyttsx3'
    """
    if engine_name == "gTTS":
        data = tts_bytes_from_gtts(text, lang_code)
        return data, "audio/mpeg"
    elif engine_name == "pyttsx3":
        data = tts_bytes_from_pyttsx3(text)
        return data, "audio/wav"
    else:
        raise RuntimeError("Unknown TTS engine selected.")

def convert_to_mp3_if_needed(audio_bytes: bytes, mime: str) -> (bytes, str):
    """
    Convert provided audio bytes to MP3 bytes if not already MP3 and ffmpeg is available.
    Returns (bytes, mime).
    """
    if not audio_bytes:
        return audio_bytes, mime
    # already mp3
    if mime == "audio/mpeg":
        return audio_bytes, mime
    # require ffmpeg to convert
    if shutil.which("ffmpeg") is None:
        # can't convert; return original
        return audio_bytes, mime
    # write input temp file with appropriate suffix
    suffix = ".wav" if mime == "audio/wav" else ".bin"
    in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        in_tmp.write(audio_bytes)
        in_tmp.flush()
        in_tmp.close()
        out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        out_tmp.close()
        # convert to mp3 using ffmpeg
        cmd = [
            "ffmpeg", "-y", "-i", in_tmp.name,
            "-codec:a", "libmp3lame", "-b:a", "192k", out_tmp.name
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(out_tmp.name, "rb") as f:
                mp3_bytes = f.read()
            return mp3_bytes, "audio/mpeg"
        except Exception:
            # conversion failed; return original
            return audio_bytes, mime
    finally:
        try:
            os.remove(in_tmp.name)
        except Exception:
            pass
        try:
            os.remove(out_tmp.name)
        except Exception:
            pass

# Streamlit UI
st.title("Song Translation — upload audio/video or paste lyrics")

col1, col2 = st.columns(2)
with col1:
    input_mode = st.radio("Input type", ["Upload audio/video", "Paste text"])
with col2:
    model_size = st.selectbox("Whisper model (transcription)", ["tiny", "base", "small", "medium", "large"], index=2)

target_lang_name = st.selectbox("Target language", sorted(list(LANGUAGES.values())), index=0)
# map name back to code
lang_code_map = {name: code for code, name in LANGUAGES.items()}
target_lang = lang_code_map[target_lang_name]

uploaded_file = None
pasted_text = ""
if input_mode == "Upload audio/video":
    uploaded_file = st.file_uploader("Upload audio or video file", type=["mp3","wav","m4a","mp4","mov","mkv","aac","ogg"])
else:
    pasted_text = st.text_area("Paste song lyrics/text here")

# Add TTS option
enable_tts = st.checkbox("Enable text-to-speech for translated output", value=True)

# Choose engine if TTS enabled
tts_engine = "gTTS"
if enable_tts:
    tts_engine = st.selectbox("TTS engine", ["gTTS (online)", "pyttsx3 (offline)"])
    # normalize selection
    tts_engine_key = "gTTS" if tts_engine.startswith("gTTS") else "pyttsx3"

    # Offer installs for missing engines
    if tts_engine_key == "gTTS" and not is_gtts_available():
        st.warning("gTTS is not installed. Install gTTS to enable online TTS.")
        if st.button("Install gTTS"):
            with st.spinner("Installing gTTS..."):
                try:
                    install_gtts()
                    st.success("gTTS installed. Reloading the app...")
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Installation failed: {e}")
    if tts_engine_key == "pyttsx3" and not is_pyttsx3_available():
        st.warning("pyttsx3 is not installed. Install pyttsx3 to enable offline TTS.")
        if st.button("Install pyttsx3"):
            with st.spinner("Installing pyttsx3..."):
                try:
                    install_pyttsx3()
                    st.success("pyttsx3 installed. Reloading the app...")
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Installation failed: {e}")

if st.button("Process"):
    if input_mode == "Upload audio/video" and not uploaded_file:
        st.warning("Please upload a file.")
    elif input_mode == "Paste text" and not pasted_text.strip():
        st.warning("Please paste some text.")
    else:
        with st.spinner("Working..."):
            original_text = ""
            # handle upload
            if uploaded_file:
                path = save_uploaded_file(uploaded_file)
                ext = os.path.splitext(path)[1].lower()
                try:
                    if ext in [".mp4", ".mov", ".mkv", ".avi", ".webm"]:
                        audio_path = extract_audio_from_video(path)
                    else:
                        audio_path = path
                    original_text = transcribe_audio(audio_path, model_size=model_size)
                except Exception as e:
                    st.error(f"Could not extract/transcribe audio: {e}")
                    original_text = ""
                # cleanup temp files
                try:
                    os.remove(path)
                except Exception:
                    pass
                try:
                    if audio_path != path:
                        os.remove(audio_path)
                except Exception:
                    pass
            else:
                original_text = pasted_text

            translated = translate_text(original_text, target_lang, src_lang="auto")

        st.subheader("Original text")
        st.text_area("Original", value=original_text, height=200)
        st.subheader(f"Translated text ({target_lang_name})")
        st.text_area("Translated", value=translated, height=200)

        # New: generate and present TTS audio if enabled
        if enable_tts:
            try:
                # determine engine key
                engine_key = "gTTS" if tts_engine.startswith("gTTS") else "pyttsx3"
                audio_bytes, mime = generate_tts_bytes(translated, target_lang, engine_key)
                if audio_bytes:
                    # Try to convert to MP3 for best browser compatibility
                    final_bytes, final_mime = convert_to_mp3_if_needed(audio_bytes, mime)
                    audio_io = io.BytesIO(final_bytes)
                    audio_io.seek(0)
                    st.info(f"Generated audio: {len(final_bytes)} bytes (served as {final_mime})")
                    # Always pass raw bytes and the final mime so browser can play it
                    st.audio(audio_io.getvalue(), format=final_mime)
                    st.download_button(
                        "Download audio",
                        data=audio_io.getvalue(),
                        file_name=f"translated_{target_lang}.{ 'mp3' if final_mime=='audio/mpeg' else 'wav' }",
                        mime=final_mime
                    )
                else:
                    st.warning("TTS produced no audio bytes.")
            except RuntimeError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"TTS failed: {e}")

        st.download_button(
            "Download translated text",
            translated,
            file_name=f"translated_{target_lang}.txt",
            mime="text/plain"
        )