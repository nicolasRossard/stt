"""Main Streamlit application for file-based French transcription."""

import logging
import sys
from pathlib import Path

import streamlit as st

# Add src to path for local imports
# app.py is in src/kyutai_stt/, so parent.parent is src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from kyutai_stt.audio.audio_saver import AudioSaver, AudioSaverConfig
from kyutai_stt.correction.text_corrector import TextCorrector, TextCorrectionConfig
from kyutai_stt.transcription.kyutai_client import KyutaiClient, KyutaiConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Page configuration
st.set_page_config(
    page_title="Transcription Française",
    page_icon="🎤",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS for styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .transcript-box {
        background-color: #fff3e0;
        border: 2px solid #ff9800;
        border-radius: 0.5rem;
        padding: 1rem;
        min-height: 150px;
        font-size: 1.1rem;
        color: #333;
    }
    .corrected-box {
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
        border-radius: 0.5rem;
        padding: 1rem;
        min-height: 150px;
        font-size: 1.1rem;
        color: #1b5e20;
    }
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
    }
    .status-recording {
        background-color: #dc3545;
        animation: blink 1s infinite;
    }
    .status-idle {
        background-color: #28a745;
    }
    .status-loading {
        background-color: #ffc107;
    }
    @keyframes blink {
        50% { opacity: 0.5; }
    }
</style>
""",
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "is_recording" not in st.session_state:
        st.session_state.is_recording = False

    if "raw_transcript" not in st.session_state:
        st.session_state.raw_transcript = ""

    if "corrected_transcript" not in st.session_state:
        st.session_state.corrected_transcript = ""

    if "kyutai_client" not in st.session_state:
        st.session_state.kyutai_client = None

    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False

    if "text_corrector" not in st.session_state:
        st.session_state.text_corrector = None

    if "audio_saver" not in st.session_state:
        st.session_state.audio_saver = None

    if "recorded_audio" not in st.session_state:
        st.session_state.recorded_audio = None

    if "current_recording_file" not in st.session_state:
        st.session_state.current_recording_file = None

    if "selected_file" not in st.session_state:
        st.session_state.selected_file = None


def load_model() -> bool:
    """
    Load the Kyutai STT model.

    Returns:
        True if model loaded successfully, False otherwise.
    """
    if st.session_state.model_loaded:
        return True

    try:
        with st.spinner("Chargement du modèle Kyutai STT (kyutai/stt-1b-en_fr)..."):
            config = KyutaiConfig()
            client = KyutaiClient(config)
            client.load_model()
            st.session_state.kyutai_client = client
            st.session_state.model_loaded = True
            logger.info("Kyutai client initialized")
            return True
    except Exception as e:
        logger.exception("Failed to initialize Kyutai client")
        st.error(f"Erreur lors du chargement du modèle: {e}")
        return False


def get_text_corrector() -> TextCorrector | None:
    """
    Get or create the text corrector.

    Returns:
        TextCorrector instance or None if initialization failed.
    """
    if st.session_state.text_corrector is None:
        try:
            config = TextCorrectionConfig()
            corrector = TextCorrector(config)
            corrector.initialize()
            st.session_state.text_corrector = corrector
            logger.info("Text corrector initialized")
        except Exception as e:
            logger.exception("Failed to initialize text corrector")
            st.warning(f"Correcteur de texte non disponible: {e}")
            return None

    return st.session_state.text_corrector


def get_audio_saver() -> AudioSaver:
    """
    Get or create the audio saver.

    Returns:
        AudioSaver instance.
    """
    if st.session_state.audio_saver is None:
        config = AudioSaverConfig()
        st.session_state.audio_saver = AudioSaver(config)
        logger.info("Audio saver initialized")

    return st.session_state.audio_saver


def render_header() -> None:
    """Render the application header."""
    st.markdown(
        '<p class="main-header">🎤 Transcription Française</p>', unsafe_allow_html=True
    )
    st.markdown(
        '<p class="sub-header">Enregistrement audio avec transcription différée</p>',
        unsafe_allow_html=True,
    )


def render_status() -> None:
    """Render the recording status indicator."""
    if st.session_state.model_loaded:
        status_class = (
            "status-recording" if st.session_state.is_recording else "status-idle"
        )
        status_text = (
            "🔴 Enregistrement en cours"
            if st.session_state.is_recording
            else "🟢 Modèle prêt"
        )
    else:
        status_class = "status-loading"
        status_text = "🟡 Modèle non chargé"

    st.markdown(
        f'<div style="text-align: center; margin-bottom: 1rem;">'
        f'<span class="status-indicator {status_class}"></span>'
        f"{status_text}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_model_controls() -> None:
    """Render model loading controls."""
    st.markdown("### 🤖 Modèle STT")

    col1, col2 = st.columns(2)

    with col1:
        if not st.session_state.model_loaded:
            if st.button(
                "📥 Charger le modèle", use_container_width=True, type="primary"
            ):
                load_model()
                st.rerun()
        else:
            st.success("✅ Modèle chargé")

    with col2:
        if st.session_state.model_loaded:
            if st.button("🔄 Recharger le modèle", use_container_width=True):
                if st.session_state.kyutai_client:
                    st.session_state.kyutai_client.close()
                st.session_state.kyutai_client = None
                st.session_state.model_loaded = False
                st.rerun()


def render_audio_controls() -> None:
    """Render the audio recording controls with audio-recorder-streamlit."""
    st.markdown("### 🎙️ Entrée Audio")

    # Only enable recording if model is loaded
    if not st.session_state.model_loaded:
        st.warning(
            "⚠️ Veuillez d'abord charger le modèle pour activer la transcription."
        )
        return

    # Import audio recorder
    try:
        from audio_recorder_streamlit import audio_recorder

        st.write("Cliquez sur le micro, parlez, puis cliquez à nouveau pour arrêter.")

        # Audio recorder component
        audio_bytes = audio_recorder(
            text="🎙️ Enregistrer",
            recording_color="#dc3545",
            neutral_color="#28a745",
            icon_name="microphone",
            icon_size="2x",
        )

        # If audio was recorded
        if audio_bytes:
            st.success("✅ Enregistrement terminé !")

            # Play back the audio
            st.audio(audio_bytes, format="audio/wav")

            # Save to file
            audio_saver = get_audio_saver()
            filepath = audio_saver.save_audio_bytes(audio_bytes)
            st.session_state.current_recording_file = str(filepath)

            st.success(f"📁 Audio sauvegardé: {filepath.name}")

            # Auto-select this file
            st.session_state.selected_file = str(filepath)

    except ImportError:
        st.error(
            "audio-recorder-streamlit n'est pas installé. Exécutez: `uv add audio-recorder-streamlit`"
        )


def render_recordings_list() -> None:
    """Render list of available recordings and transcription controls."""
    st.markdown("### 📁 Fichiers Disponibles")

    audio_saver = get_audio_saver()
    recordings = audio_saver.list_recordings()

    if not recordings:
        st.info("Aucun enregistrement disponible. Utilisez le microphone ci-dessus.")
        return

    # Display recordings in a selectbox
    file_options = {f.name: str(f) for f in recordings}
    selected_name = st.selectbox(
        "Sélectionner un fichier audio:", options=list(file_options.keys()), index=0
    )

    if selected_name:
        st.session_state.selected_file = file_options[selected_name]

    # Action buttons
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📝 Transcrire", use_container_width=True, type="primary"):
            transcribe_selected_file()

    with col2:
        if st.button("🗑️ Supprimer", use_container_width=True):
            if st.session_state.selected_file:
                audio_saver.delete_recording(st.session_state.selected_file)
                st.session_state.selected_file = None
                st.rerun()

    with col3:
        # Show audio player for selected file
        if st.session_state.selected_file:
            st.audio(st.session_state.selected_file)


def transcribe_selected_file() -> None:
    """Transcribe the selected audio file."""
    if not st.session_state.selected_file:
        st.warning("Veuillez sélectionner un fichier audio.")
        return

    if not st.session_state.model_loaded:
        st.warning("Le modèle n'est pas chargé.")
        return

    client = st.session_state.kyutai_client
    if client is None:
        st.error("Client Kyutai non initialisé.")
        return

    with st.spinner("Transcription en cours..."):
        try:
            transcript = client.transcribe_file(st.session_state.selected_file)

            if transcript:
                st.session_state.raw_transcript = transcript

                # Apply correction
                corrector = get_text_corrector()
                if corrector:
                    corrected = corrector.correct(transcript)
                    st.session_state.corrected_transcript = corrected
                else:
                    st.session_state.corrected_transcript = transcript

                st.success("✅ Transcription terminée!")
                st.rerun()
            else:
                st.warning("Aucune transcription obtenue.")

        except Exception as e:
            logger.exception("transcribe_selected_file :: Error")
            st.error(f"Erreur lors de la transcription: {e}")


def render_transcripts() -> None:
    """Render the transcription display areas."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📝 Transcription Brute")

        # Raw transcript display
        raw_text = st.session_state.raw_transcript or "En attente de transcription..."
        st.markdown(
            f'<div class="transcript-box">{raw_text}</div>', unsafe_allow_html=True
        )

        # Copy button for raw transcript
        if st.session_state.raw_transcript:
            if st.button("📋 Copier texte brut", key="copy_raw"):
                st.code(st.session_state.raw_transcript, language=None)
                st.success("Texte copié!")

    with col2:
        st.markdown("### ✨ Texte Corrigé")

        # Corrected transcript display
        corrected_text = (
            st.session_state.corrected_transcript or "En attente de transcription..."
        )
        st.markdown(
            f'<div class="corrected-box">{corrected_text}</div>', unsafe_allow_html=True
        )

        # Copy button for corrected transcript
        if st.session_state.corrected_transcript:
            if st.button("📋 Copier texte corrigé", key="copy_corrected"):
                st.code(st.session_state.corrected_transcript, language=None)
                st.success("Texte copié!")


def render_actions() -> None:
    """Render action buttons."""
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🗑️ Effacer tout", use_container_width=True):
            st.session_state.raw_transcript = ""
            st.session_state.corrected_transcript = ""
            st.rerun()

    with col2:
        # Export to TXT
        if st.session_state.corrected_transcript:
            st.download_button(
                label="💾 Exporter TXT",
                data=st.session_state.corrected_transcript,
                file_name="transcription.txt",
                mime="text/plain",
                use_container_width=True,
            )

    with col3:
        # Export to audio/output directory
        if st.session_state.corrected_transcript:
            if st.button("📁 Sauvegarder", use_container_width=True):
                audio_saver = get_audio_saver()
                filepath = audio_saver.export_transcript(
                    st.session_state.corrected_transcript
                )
                st.success(f"Transcription sauvegardée: {filepath.name}")


def render_info() -> None:
    """Render information and help section."""
    with st.expander("ℹ️ Aide & Information"):
        st.markdown("""
        **Comment utiliser:**

        1. Cliquez sur **Charger le modèle** pour charger Kyutai STT
        2. Cliquez sur **Start** pour activer votre microphone
        3. Parlez en français dans votre microphone
        4. Cliquez sur **Stop** pour arrêter et sauvegarder l'audio
        5. Sélectionnez le fichier dans la liste
        6. Cliquez sur **Transcrire** pour obtenir la transcription
        7. Le texte corrigé sera affiché à droite

        **Corrections appliquées:**

        - Suppression des hésitations (euh, hum, etc.)
        - Correction orthographique
        - Correction grammaticale
        - Reformulation légère

        **Notes techniques:**

        - Modèle: Kyutai STT (kyutai/stt-1b-en_fr)
        - Taille: ~1B paramètres (~2GB à télécharger)
        - Taux d'échantillonnage: 24kHz
        - Les fichiers audio sont sauvegardés dans `audio/recordings/`
        """)


def main() -> None:
    """Main application entry point."""
    init_session_state()

    render_header()
    render_status()
    render_model_controls()
    render_audio_controls()
    render_recordings_list()
    render_transcripts()
    render_actions()
    render_info()


if __name__ == "__main__":
    main()
