# TASKS

## Streamlit Live French Transcription with Kyutai STT

### Phase 1: Project Setup
* [x] Create Makefile with standard commands
* [x] Create documentation/TASKS.md
* [x] Create documentation/plans/ directory
* [x] Set up source package structure (src/kyutai_stt/)
* [ ] Install core dependencies (deferred to end)

### Phase 2: Kyutai STT Integration
* [x] Research Kyutai STT Python SDK/API
* [ ] Install Kyutai dependencies (moshi package)
* [x] Create KyutaiClient class for streaming transcription
* [x] Implement audio chunk handling
* [x] Handle VAD (Voice Activity Detection) for sentence segmentation

### Phase 3: Audio Capture
* [x] Implement WebRTC audio capture with streamlit-webrtc
* [x] Create Play/Stop button controls
* [x] Handle audio format conversion (browser → Kyutai format)
* [x] Implement audio streaming to Kyutai STT

### Phase 4: Streamlit UI
* [x] Create single-page layout
* [x] Implement transcription display area (live update)
* [x] Add corrected text display area
* [x] Add copy buttons for both text versions
* [x] Style and UX improvements

### Phase 5: Text Correction (FR→FR)
* [x] Implement text correction module
* [x] Integrate LanguageTool for French
* [x] Handle hesitation word removal ("euh", "hum")
* [x] Apply spelling correction
* [x] Apply reformulation for clarity

### Phase 6: Testing & Documentation
* [ ] Add unit tests for core modules
* [x] Create comprehensive README
* [ ] Document installation and usage

---

## Ticket - Changement approche transcription fichier audio

### Phase 7: Refactor to File-based Transcription
* [x] Create folder structure (audio/recordings, audio/output)
* [x] Create audio_saver.py module for WAV file handling
* [x] Add transcribe_file method to KyutaiClient
* [x] Refactor app.py to file-based recording approach
* [x] Remove real-time callback approach
* [ ] Test end-to-end workflow