import pretty_midi
import glob
import os

files = glob.glob('outputs/generated_midis/*.mid')

for f in sorted(files):
    if '01' not in f and 'survey' not in f:
        continue

    try:
        pm = pretty_midi.PrettyMIDI(f)
        notes = []
        for inst in pm.instruments:
            notes.extend(inst.notes)
            
        print(f"File: {os.path.basename(f)}")
        print(f"  Total Note Count: {len(notes)}")
        if len(notes) > 0:
            print(f"  Total Duration: {max(n.end for n in notes):.2f}s")
            print(f"  Pitch Range: {min(n.pitch for n in notes)} to {max(n.pitch for n in notes)}")
            
            starts = set(round(n.start, 3) for n in notes)
            print(f"  Rhythmic Variance: {len(starts)} unique start times")
            if len(starts) == 1:
                print("  Rhythmic Analysis: All notes are on the SAME time-step (stacked chord).")
            else:
                print(f"  Rhythmic Analysis: Notes are temporally spread out.")
        else:
            print("  Total Duration: 0.00s")
            print("  Pitch Range: N/A")
            print("  Rhythmic Variance: 0 unique start times")
            print("  Rhythmic Analysis: Sequence is entirely silent.")
        print("-" * 60)
    except Exception as e:
        print(f"Error parsing {f}: {e}")
