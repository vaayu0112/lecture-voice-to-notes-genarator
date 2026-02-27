import streamlit as st
from transcribe import process_audio
from audio_recorder_streamlit import audio_recorder
import tempfile

st.set_page_config(page_title="Lecture Voice → Notes", layout="wide")

st.title("🎙 Lecture Voice → Notes Generator")

st.header("🎤 Record from Microphone")

audio_bytes = audio_recorder(
    text="Click to record",
    recording_color="#e74c3c",
    neutral_color="#2ecc71",
    icon_name="microphone",
    icon_size="2x",
)

st.header("📂 OR Upload Audio")

uploaded_file = st.file_uploader(
    "Upload lecture audio",
    type=["wav", "mp3", "m4a"]
)

audio_path = None

# if microphone recorded
if audio_bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(audio_bytes)
        audio_path = f.name
    st.audio(audio_bytes)

# if file uploaded
elif uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        audio_path = tmp.name
    st.audio(uploaded_file)

# process audio
if audio_path:
    if st.button("Generate Notes"):

        with st.spinner("Processing audio..."):
            result = process_audio(audio_path)

        st.success("Done!")

        st.subheader("📝 Transcript")
        for line in result["transcript"]:
            st.write(line)

        st.subheader("🧠 Summary")
        st.write(result["summary"])

        st.subheader("📌 Key Points")
        for p in result["key_points"]:
            st.write("•", p)

        st.subheader("📖 Definitions")
        for d in result["definitions"]:
            st.write("•", d)

        st.subheader("🎴 Flashcards")
        for card in result["flashcards"]:
            st.write("**Q:**", card["question"])
            st.write("**A:**", card["answer"])
            st.write("---")