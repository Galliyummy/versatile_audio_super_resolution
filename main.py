import configparser
import os
import shutil
import subprocess
from pydub import AudioSegment

# Load config
config = configparser.ConfigParser()
config.read('config.ini')

cfg = config['AudioSuperResolution']
input_audio_file = cfg.get('input_audio_file')
save_path = cfg.get('save_path', './output')
model_name = cfg.get('model_name', 'basic')
device = cfg.get('device', None)
overlap_ms = cfg.getint('overlap_ms', 512)
segment_ms = 5120  # fixed segment of 5.12s
ddim_steps = cfg.getint('ddim_steps', 50)
guidance_scale = cfg.getfloat('guidance_scale', 7.5)
seed = cfg.getint('seed', 42)
suffix = cfg.get('suffix', '_enhanced')

# Clear output folder
if os.path.exists(save_path):
    shutil.rmtree(save_path)
os.makedirs(save_path)
left_folder = os.path.join(save_path, 'left')
right_folder = os.path.join(save_path, 'right')
os.makedirs(left_folder)
os.makedirs(right_folder)

# Load audio
audio = AudioSegment.from_wav(input_audio_file)
left_channel, right_channel = audio.split_to_mono()

# Chunk function
def chunk_audio_with_overlap(channel_audio, segment_ms, overlap_ms):
    chunks = []
    start = 0
    while start < len(channel_audio):
        end = min(start + segment_ms, len(channel_audio))
        chunks.append(channel_audio[start:end])
        if end == len(channel_audio):
            break
        start += segment_ms - overlap_ms
    return chunks

# Save chunks
def save_chunks(channel_audio, folder, channel_name):
    chunks = chunk_audio_with_overlap(channel_audio, segment_ms, overlap_ms)
    paths = []
    for idx, segment in enumerate(chunks, start=1):
        chunk_filename = f"{idx:04d}.wav"
        path = os.path.join(folder, chunk_filename)
        segment.export(path, format='wav')
        paths.append(path)
    return paths

print("Creating chunks for left channel...")
left_paths = save_chunks(left_channel, left_folder, 'left')
print("Creating chunks for right channel...")
right_paths = save_chunks(right_channel, right_folder, 'right')

# Process chunks with audiosr
def process_with_audiosr(file_paths, folder):
    batch_list = os.path.join(folder, 'batch.lst')
    with open(batch_list, 'w') as f:
        for path in file_paths:
            f.write(path + '\n')

    # Build audiosr command
    cmd = [
        'audiosr',
        '-il', batch_list,
        '-s', folder,
        '--model_name', model_name,
        '--device', device if device else '',
        '--ddim_steps', str(ddim_steps),
        '--guidance_scale', str(guidance_scale),
        '--seed', str(seed),
        '--suffix', '_sr'
    ]
    cmd = [c for c in cmd if c] # remove empty strings

    print(f"Running audiosr on {folder}...")
    subprocess.run(cmd, check=True)

# Run audiosr on left and right chunks
process_with_audiosr(left_paths, left_folder)
process_with_audiosr(right_paths, right_folder)

# Helper to get latest folder
def get_latest_folder(parent_folder):
    folders = [os.path.join(parent_folder, f) for f in os.listdir(parent_folder)
               if os.path.isdir(os.path.join(parent_folder, f))]
    if not folders:
        raise FileNotFoundError(f"No folders found in {parent_folder}")
    latest_folder = max(folders, key=os.path.getctime)
    return latest_folder

# Recombine processed chunks
def recombine_processed_chunks(folder, crossfade_ms):
    files = sorted([f for f in os.listdir(folder) if f.endswith('_sr.wav')])
    if not files:
        raise FileNotFoundError(f"No processed WAV files found in {folder}")
    audio_out = AudioSegment.from_wav(os.path.join(folder, files[0]))
    for f in files[1:]:
        segment = AudioSegment.from_wav(os.path.join(folder, f))
        audio_out = audio_out.append(segment, crossfade=crossfade_ms)
    return audio_out

# Get latest timestamped folders
left_processed_folder = get_latest_folder(left_folder)
right_processed_folder = get_latest_folder(right_folder)

print("Recombining left channel...")
left_final = recombine_processed_chunks(left_processed_folder, overlap_ms)
print("Recombining right channel...")
right_final = recombine_processed_chunks(right_processed_folder, overlap_ms)

# Merge stereo
stereo_final = AudioSegment.from_mono_audiosegments(left_final, right_final)

# Export
output_file = os.path.join(save_path, os.path.splitext(os.path.basename(input_audio_file))[0] + suffix + '.wav')
stereo_final.export(output_file, format='wav')
print(f"Final enhanced stereo audio saved to {output_file}")