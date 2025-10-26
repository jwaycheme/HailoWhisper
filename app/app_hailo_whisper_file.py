import argparse
import os
from app.hailo_whisper_pipeline import HailoWhisperPipeline
from common.audio_utils import load_audio
from common.preprocessing import preprocess, improve_input_audio
from common.postprocessing import clean_transcription
from app.whisper_hef_registry import HEF_REGISTRY

def main():
    parser = argparse.ArgumentParser(description="Whisper Hailo Pipeline (file input)")
    parser.add_argument("--hw-arch", type=str, default="hailo8",
                        choices=["hailo8", "hailo8l", "hailo10h"],
                        help="Hardware architecture to use (default: hailo8)")
    parser.add_argument("--variant", type=str, default="base",
                        choices=["base", "tiny", "tiny.en"],
                        help="Whisper variant (default: base)")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input .wav file")
    args = parser.parse_args()

    # Resolve HEF paths
    encoder_path = HEF_REGISTRY[args.variant][args.hw_arch]["encoder"]
    decoder_path = HEF_REGISTRY[args.variant][args.hw_arch]["decoder"]

    # Init pipeline
    pipeline = HailoWhisperPipeline(encoder_path, decoder_path, args.variant)

    # Load + preprocess audio
    audio = load_audio(args.input)
    audio = improve_input_audio(audio)
    chunk_length = 5 if args.variant == "base" else 10
    if args.variant == "base":
        print("⚠ Using base model: forcing chunk_length=5s to match HEF")
        chunk_length = 5
    else:
        chunk_length = 10
    if args.variant == "base":
        print("⚠ Using base model: forcing chunk_length=5s to match HEF")
        chunk_length = 5
    else:
        chunk_length = 10

    if args.variant == "base":
        print("⚠ Using base model: forcing chunk_length=5s to match HEF")
        chunk_length = 5
    else:
        chunk_length = 10

    input_features = preprocess(audio, chunk_length=chunk_length)
    print(f"DEBUG: got {len(input_features)} mel chunks")
    for i, mel in enumerate(input_features[:2]):
        print(f"DEBUG mel[{i}] shape:", getattr(mel, "shape", None), getattr(mel, "dtype", None))
    print(f"DEBUG: got {len(input_features)} mel chunks")
    for i, mel in enumerate(input_features[:2]):
        print(f"DEBUG mel[{i}] shape:", getattr(mel, "shape", None), getattr(mel, "dtype", None))
    print(f"DEBUG: got {len(input_features)} mel chunks")
    for i, mel in enumerate(input_features[:2]):
        print(f"DEBUG mel[{i}] shape:", getattr(mel, "shape", None), getattr(mel, "dtype", None))
    print(f"DEBUG: got {len(input_features)} mel chunks")
    for i, mel in enumerate(input_features[:2]):
        print(f"DEBUG mel[{i}] shape:", getattr(mel, "shape", None), getattr(mel, "dtype", None))

    # Run inference
    result_texts = []
    for mel in input_features:
        pipeline.send_data(mel)
        result_texts.append(pipeline.get_transcription())
    result = " ".join(result_texts)

    # Postprocess
    print("RAW RESULT:", result)
    text = clean_transcription(result)
    print(f"Transcription: {text}")

if __name__ == "__main__":
    main()
