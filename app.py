import streamlit as st
import os
import io
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import tempfile
import warnings

warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Speech Analytics Exam Tool",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Download NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

# App title and description
st.title("🎤 Speech Analytics Exam Tool")
st.markdown("""
Analyze audio files for emotional sentiment using audio features and text analysis.
Upload an audio file to perform complete analysis for your exam questions.
""")

# Sidebar for file upload and info
with st.sidebar:
    st.header("📁 Upload Audio File")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'm4a', 'flac'],
        help="Supported formats: WAV, MP3, M4A, FLAC"
    )

    st.header("ℹ️ Exam Instructions")
    st.markdown("""
    **Questions to Answer:**
    1. Audio Loading & Inspection
    2. Audio Visualization
    3. Audio Feature Extraction
    4. Transcription & Text Sentiment
    5. Final Sentiment Classification
    """)

    st.header("🛠️ Features Analyzed")
    st.markdown("""
    - Sample Rate & Duration
    - Waveform & Spectrogram
    - RMSE, ZCR, MFCCs
    - Spectral Centroid
    - Text Transcription
    - VADER Sentiment Analysis
    - Combined Sentiment Classification
    """)


def interpret_features(rmse, zcr, mfccs, spectral_centroid):
    """Interpret audio features for tone analysis"""
    interpretations = []

    # RMSE interpretation (energy/volume)
    if rmse < 0.01:
        interpretations.append("Low energy (soft-spoken)")
    elif rmse < 0.05:
        interpretations.append("Moderate energy")
    else:
        interpretations.append("High energy (loud/energetic)")

    # ZCR interpretation (pitch variation)
    if zcr < 0.05:
        interpretations.append("Low pitch variation (monotonous)")
    elif zcr < 0.1:
        interpretations.append("Moderate pitch variation")
    else:
        interpretations.append("High pitch variation (animated)")

    # Spectral centroid interpretation (brightness)
    if spectral_centroid < 1000:
        interpretations.append("Darker tone (warmer sound)")
    elif spectral_centroid < 3000:
        interpretations.append("Neutral brightness")
    else:
        interpretations.append("Brighter tone (sharper sound)")

    # MFCC interpretation (timbre/texture)
    mfcc_variance = np.var(mfccs)
    if mfcc_variance < 5:
        interpretations.append("Simple timbre (clean)")
    elif mfcc_variance < 20:
        interpretations.append("Complex timbre (rich)")
    else:
        interpretations.append("Very complex timbre (textured)")

    return "; ".join(interpretations)


def transcribe_audio_simple(audio_path):
    """Simple transcription using available libraries"""
    transcript = ""
    method = "Demo"

    # Try Whisper first
    try:
        import whisper
        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
        transcript = result["text"]
        method = "Whisper"
        return transcript, method
    except Exception as e:
        st.warning(f"Whisper failed: {str(e)}")

    # Try SpeechRecognition
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            transcript = recognizer.recognize_google(audio_data)
        method = "SpeechRecognition"
        return transcript, method
    except Exception as e:
        st.warning(f"SpeechRecognition failed: {str(e)}")

    # If all methods fail, use a dummy transcript for demonstration
    if transcript == "":
        transcript = "This is a sample transcript for demonstration purposes. Please ensure you have whisper or speech_recognition properly installed for real transcription."
        method = "Demo"

    return transcript, method


def analyze_text_sentiment(text):
    """Perform VADER sentiment analysis on text"""
    analyzer = SentimentIntensityAnalyzer()
    sentiment_scores = analyzer.polarity_scores(text)

    # Determine sentiment label
    compound = sentiment_scores['compound']
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        'pos': round(sentiment_scores['pos'], 4),
        'neg': round(sentiment_scores['neg'], 4),
        'neu': round(sentiment_scores['neu'], 4),
        'compound': round(sentiment_scores['compound'], 4),
        'label': label
    }


def combine_sentiment(audio_features, text_sentiment):
    """Combine audio and text sentiment for final classification"""
    audio_tone = audio_features.get('tone_interpretation', '')
    text_label = text_sentiment.get('label', 'Neutral')
    text_compound = text_sentiment.get('compound', 0)

    # Extract emotional cues from audio features
    audio_lower = audio_tone.lower()
    positive_audio_cues = ['energetic', 'animated', 'bright']
    negative_audio_cues = ['monotonous', 'soft-spoken', 'darker']

    # Determine audio sentiment
    audio_sentiment = "Neutral"
    for cue in positive_audio_cues:
        if cue in audio_lower:
            audio_sentiment = "Positive"
            break

    for cue in negative_audio_cues:
        if cue in audio_lower:
            audio_sentiment = "Negative"
            break

    # Combine audio and text sentiment
    # Weight text sentiment more heavily (60%) than audio (40%)
    if text_label == "Positive":
        text_weight = 0.6
    elif text_label == "Negative":
        text_weight = -0.6
    else:
        text_weight = 0

    if audio_sentiment == "Positive":
        audio_weight = 0.4
    elif audio_sentiment == "Negative":
        audio_weight = -0.4
    else:
        audio_weight = 0

    combined_score = text_weight + audio_weight

    # Determine final label
    if combined_score > 0.1:
        final_label = "Positive"
    elif combined_score < -0.1:
        final_label = "Negative"
    else:
        final_label = "Neutral"

    # Generate justification
    justifications = []
    justifications.append(f"**Text sentiment**: {text_label} (compound score: {text_compound:.3f})")
    justifications.append(f"**Audio tone analysis**: {audio_tone}")

    if final_label == text_label and audio_sentiment == text_label:
        justification = "Both audio characteristics and text content strongly indicate this sentiment."
    elif final_label == text_label:
        justification = "Text content primarily drives this sentiment classification."
    elif final_label == audio_sentiment:
        justification = "Audio characteristics override text content for sentiment classification."
    else:
        justification = "Mixed signals between audio and text result in neutral classification."

    justifications.append(justification)

    return {
        'final_label': final_label,
        'justification': " ".join(justifications),
        'audio_sentiment': audio_sentiment,
        'text_sentiment': text_label,
        'combined_score': round(combined_score, 2)
    }


def analyze_audio(uploaded_file):
    """Main analysis function"""
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    try:
        # Load audio file
        y, sr = librosa.load(tmp_path, sr=None)

        # Create tabs for different sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "1️⃣ Audio Inspection",
            "2️⃣ Visualization",
            "3️⃣ Feature Extraction",
            "4️⃣ Text Analysis",
            "5️⃣ Final Sentiment"
        ])

        with tab1:
            st.header("📊 1. Audio Loading & Inspection")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Sample Rate", f"{sr} Hz")
            with col2:
                duration = librosa.get_duration(y=y, sr=sr)
                st.metric("Duration", f"{duration:.2f} seconds")
            with col3:
                st.metric("Waveform Shape", str(y.shape))

            # Audio player
            st.audio(uploaded_file, format=f'audio/{uploaded_file.name.split(".")[-1]}')

            st.info("""
            **Exam Question 1 Answer:**
            - Sample Rate: Number of samples per second (Hz)
            - Duration: Length of audio in seconds  
            - Waveform Shape: Array dimensions of audio data
            """)

        with tab2:
            st.header("📈 2. Audio Visualization")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Waveform Plot")
                fig1, ax1 = plt.subplots(figsize=(10, 4))
                librosa.display.waveshow(y, sr=sr, ax=ax1)
                ax1.set_title('Waveform')
                ax1.set_xlabel('Time (s)')
                ax1.set_ylabel('Amplitude')
                st.pyplot(fig1)

            with col2:
                st.subheader("Spectrogram (STFT)")
                fig2, ax2 = plt.subplots(figsize=(10, 4))
                D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
                img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax2)
                plt.colorbar(img, ax=ax2, format='%+2.0f dB')
                ax2.set_title('Spectrogram (STFT)')
                st.pyplot(fig2)

            st.info("""
            **Exam Question 2 Answer:**
            - Waveform shows amplitude variation over time
            - Spectrogram shows frequency content over time (darker = more energy)
            """)

        with tab3:
            st.header("🔬 3. Audio Feature Extraction")

            # Calculate features
            rmse = librosa.feature.rms(y=y).mean()
            zcr = librosa.feature.zero_crossing_rate(y).mean()
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfccs_mean = mfccs.mean(axis=1)
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()

            # Tone interpretation
            tone_interpretation = interpret_features(rmse, zcr, mfccs_mean, spectral_centroid)

            # Display features in columns
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Feature Values")

                st.metric("RMSE (Root Mean Square Energy)", f"{rmse:.4f}")
                st.metric("Zero-Crossing Rate (ZCR)", f"{zcr:.4f}")
                st.metric("Spectral Centroid", f"{spectral_centroid:.2f} Hz")

                st.subheader("MFCCs (Mean of first 13)")
                for i, mfcc in enumerate(mfccs_mean[:13]):
                    st.text(f"MFCC {i}: {mfcc:.4f}")

            with col2:
                st.subheader("Feature Interpretation")

                # Create feature interpretation boxes
                st.markdown(f"""
                <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin: 10px 0;">
                <h4>📊 Audio Tone Analysis</h4>
                <p style="font-size: 16px;">{tone_interpretation}</p>
                </div>
                """, unsafe_allow_html=True)

                # Feature meaning explanation
                st.subheader("What These Features Mean:")
                st.markdown("""
                - **RMSE**: Audio energy/volume (higher = louder)
                - **ZCR**: Pitch variation (higher = more animated)  
                - **MFCCs**: Timbre/texture of sound
                - **Spectral Centroid**: Brightness of sound (higher = brighter)
                """)

            st.info("""
            **Exam Question 3 Answer:**
            Features imply the audio's tone characteristics. For example:
            - High RMSE + High ZCR = Energetic, animated speech
            - Low RMSE + Low ZCR = Calm, flat speech
            """)

        with tab4:
            st.header("📝 4. Transcription & Text Sentiment")

            # Transcription
            with st.spinner("Transcribing audio..."):
                transcript, method = transcribe_audio_simple(tmp_path)

            st.subheader("Transcription")
            st.markdown(f"*Method used: {method}*")
            st.text_area("Transcript", transcript, height=150)

            # Text sentiment analysis
            st.subheader("VADER Sentiment Analysis")
            sentiment_results = analyze_text_sentiment(transcript)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Positive", f"{sentiment_results['pos']:.3f}")
            with col2:
                st.metric("Negative", f"{sentiment_results['neg']:.3f}")
            with col3:
                st.metric("Neutral", f"{sentiment_results['neu']:.3f}")
            with col4:
                st.metric("Compound", f"{sentiment_results['compound']:.3f}")

            # Sentiment label with color
            label = sentiment_results['label']
            if label == "Positive":
                color = "green"
            elif label == "Negative":
                color = "red"
            else:
                color = "gray"

            st.markdown(f"""
            <div style="background-color: {color}; color: white; padding: 10px; border-radius: 5px; text-align: center;">
            <h3>Text Sentiment: {label}</h3>
            </div>
            """, unsafe_allow_html=True)

            st.info("""
            **Exam Question 4 Answer:**
            - pos/neg/neu: Sentiment probability scores
            - compound: Overall sentiment score (-1 to 1)
            - Label: Categorical sentiment based on compound score
            """)

        with tab5:
            st.header("🎯 5. Final Sentiment Classification")

            # Prepare audio features for combination
            audio_features = {
                'tone_interpretation': tone_interpretation
            }

            # Combine sentiments
            final_results = combine_sentiment(audio_features, sentiment_results)

            # Display final sentiment
            st.subheader("Combined Sentiment Analysis")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Audio Analysis", final_results['audio_sentiment'])
            with col2:
                st.metric("Text Analysis", final_results['text_sentiment'])
            with col3:
                st.metric("Combined Score", final_results['combined_score'])

            # Final label with prominent display
            final_label = final_results['final_label']
            if final_label == "Positive":
                st.success(f"## ✅ Final Sentiment: {final_label}")
            elif final_label == "Negative":
                st.error(f"## ❌ Final Sentiment: {final_label}")
            else:
                st.warning(f"## ⚠️ Final Sentiment: {final_label}")

            # Justification
            st.subheader("Justification")
            st.markdown(final_results['justification'])

            # Summary for exam answer
            st.subheader("Exam Summary")
            st.markdown(f"""
            **Final Answer for Question 5:**
            - **Sentiment Label**: {final_label}
            - **Justification**: {final_results['justification'].split('.')[0]}
            - **Audio Contribution**: {final_results['audio_sentiment']}
            - **Text Contribution**: {final_results['text_sentiment']}
            """)

        # Clean up
        os.unlink(tmp_path)

    except Exception as e:
        st.error(f"Error analyzing audio: {str(e)}")
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# Main app logic
if uploaded_file is not None:
    # Display file info
    file_details = {
        "Filename": uploaded_file.name,
        "File size": f"{uploaded_file.size / 1024:.2f} KB",
        "File type": uploaded_file.type
    }

    with st.expander("📄 File Details", expanded=False):
        for key, value in file_details.items():
            st.write(f"**{key}:** {value}")

    # Progress bar for analysis
    progress_bar = st.progress(0)
    status_text = st.empty()

    status_text.text("Starting analysis...")
    progress_bar.progress(10)

    # Perform analysis
    analyze_audio(uploaded_file)

    progress_bar.progress(100)
    status_text.text("Analysis complete!")

    # Success message
    st.balloons()
    st.success("✅ All exam questions have been analyzed successfully!")

    # Download buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📥 Save Analysis Report"):
            # Create a simple text report
            report = f"""
            Speech Analytics Exam Report
            ============================
            File: {uploaded_file.name}

            1. Audio Loading & Inspection:
               - Sample Rate: To be filled
               - Duration: To be filled
               - Waveform Shape: To be filled

            2. Audio Visualization:
               - Waveform and Spectrogram generated

            3. Audio Feature Extraction:
               - RMSE, ZCR, MFCCs, Spectral Centroid calculated

            4. Transcription & Text Sentiment:
               - Transcript available
               - VADER sentiment scores calculated

            5. Final Sentiment Classification:
               - Combined sentiment label determined
            """

            st.download_button(
                label="Download Report",
                data=report,
                file_name="speech_analysis_report.txt",
                mime="text/plain"
            )

    with col2:
        if st.button("🔄 Analyze Another File"):
            st.rerun()

else:
    # Welcome screen when no file is uploaded
    st.info("👈 Please upload an audio file from the sidebar to begin analysis.")

    # Create example section
    with st.expander("🎧 Try with Example Audio"):
        st.markdown("""
        **If you don't have an audio file, you can create a test file:**

        1. **Create test_audio.py** in the same directory:
        ```python
        import numpy as np
        import soundfile as sf

        # Create a simple sine wave
        sample_rate = 22050
        duration = 3.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)

        # Save as WAV file
        sf.write('test_recording.wav', audio, sample_rate)
        print("Test audio file created: test_recording.wav")
        ```

        2. **Run the script** to create a test file
        3. **Upload** the generated file
        """)

    # Quick tips
    st.markdown("---")
    st.markdown("### 💡 Quick Tips for Your Exam:")
    st.markdown("""
    1. **Make sure all libraries are installed**: Run `pip install -r requirements.txt`
    2. **For real transcription**: Install whisper with `pip install openai-whisper`
    3. **If whisper fails**: The app will use demonstration text
    4. **All audio features** will work regardless of transcription
    5. **Take screenshots** of each tab for your exam submission
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: gray;">
    <p>Speech Analytics Exam Tool | Python 3.13 | PyCharm Project</p>
    <p>Libraries used: librosa, numpy, matplotlib, nltk, whisper, streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)