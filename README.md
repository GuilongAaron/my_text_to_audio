# Text-to-Audio

This project converts text into speech and plays it back. Audio is generated and played in separate threads, so playback can begin while later sentences are still being synthesized.

It can speak in a default voice, or follow the tone of a reference audio file.

## Project Structure

```
.
├── models/            # Model files
├── openvoice/         # OpenVoice code
├── speakers/          # Speaker data, including reference audio
├── main.py            # Entry point and settings
├── myVoicing.py       # Voice setup and text-to-audio conversion
├── utils.py           # Text splitting, queue processing and audio playback
├── requirements.txt   # Python dependencies
└── readme.md
```

## How It Works

```
Text → Split into segments → Input queue → [Thread A: synthesize] → Output queue → [Thread B: play]
```

1. **Initialize:** Start the audio mixer (`pygame`) and load the voicing manager (`myVoicing`).
2. **Split:** Break the input text into shorter segments.
3. **Select a voice:** Use the default speaker, or extract the tone from a reference audio file.
4. **Synthesize:** Thread A takes each segment from the input queue and generates an audio file.
5. **Play:** Thread B takes the generated audio from the output queue and plays it.
6. **Finish:** Wait for both queues to empty, stop the threads and close the mixer.

A GPU (`cuda:0`) is used when available; otherwise the program runs on the CPU.

## Getting Started

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Make sure the required model files are in `models/`.

3. Create the output folder:

   ```bash
   mkdir audio
   ```

4. Run the program from the project root, as file paths are based on the current working directory:

   ```bash
   python main.py
   ```

Generated files are saved as `audio/audio_output_0.wav`, `audio/audio_output_1.wav`, and so on.

## Configuration

Edit these variables in `main.py`:

| Variable | Description | Default |
|---|---|---|
| `messages` | The text to speak | A Japanese test announcement |
| `is_default` | Use the default voice | `True` |
| `is_referring_speaker` | Follow the tone of a reference file | `False` |
| `reference_speakers_path` | Path to the reference audio | `speakers/reference_speaker/ref.mp3` |

To use a reference voice, place your audio file at the path above and set `is_referring_speaker = True`. The default voice is then turned off automatically.

Only use recordings of people who have agreed to have their voice used.