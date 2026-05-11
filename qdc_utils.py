import glob
import re
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt


def simple_reader(path, channels, save_array=True, show_progress=True):
    '''Simple reader for QDC text files. Takes in path to text file and list of channels to readout.
    Outputs a numpy array of shape (n_events, len(channels)).'''

    ch_map = {ch: i for i, ch in enumerate(channels)}
    n_channels = len(channels)

    events = []
    event = [-1] * n_channels

    with open(path, "r") as f:
        pbar = tqdm(desc="Reading event", unit="", disable=not show_progress)

        for line in f:
            line = line.strip()

            if line.startswith("Event Num"):
                if -1 not in event:
                    events.append(event)
                    pbar.update(1)
                event = [-1] * n_channels
                continue

            if line.startswith("Ch"):
                parts = line.split()
                ch = int(parts[1].rstrip(":"))
                if ch in ch_map:
                    event[ch_map[ch]] = int(parts[2])

    if -1 not in event:
        events.append(event)

    data = np.array(events, dtype=int)

    if save_array:
        base_name = os.path.basename(path)
        save_path = os.path.join(os.path.dirname(path), f"{os.path.splitext(base_name)[0]}")
        np.save(save_path, data)
        print(f"Saved array to: {save_path}")

    return data


def qdc_reader_loop(path, channels, naming_pattern=r"(.*)", return_values=True, save_array=True, save_folder=None):
    """Reads multiple QDC text files from a directory.
    
    channels: List of channel numbers to read out (e.g. [1, 2, 3, 4])
    naming_pattern: Regex pattern to extract a value from filenames."""

    files = glob.glob(os.path.join(path, "*"))
    if len(files) == 0:
        raise FileNotFoundError(f"No files in: {path}")

    values = []
    per_file_data = []

    for file in tqdm(files, desc="Reading QDC files", unit="file", mininterval=1.5):
        fname = os.path.basename(file)
        match = re.search(naming_pattern, fname)

        if not match:
            print(f"Skipped {file} (pattern not matched)")
            continue

        val = match.group(1)
        data = simple_reader(file, channels, save_array=False, show_progress=False)

        if data.size == 0:
            print(f"Skipping {file} (no data found)")
            continue

        per_file_data.append(data)

        if return_values:
            values.append(float(val))

    if save_array:
        save_name = os.path.join(save_folder or path, "qdc_data.npz")
        np.savez(save_name, data=np.array(per_file_data, dtype=object))
        print(f"Saved data to: {save_name}")

    if return_values:
        values = np.array(values)
        sort_index = np.argsort(values)
        sorted_data = [per_file_data[i] for i in sort_index]
        return values[sort_index], sorted_data

    return per_file_data