import pretty_midi
import glob
import os

print("| File Name | Note Count | Duration (s) |")
print("|---|---|---|")

for f in sorted(glob.glob('outputs/generated_midis/*.mid')):
    try:
        pm = pretty_midi.PrettyMIDI(f)
        notes = sum(len(inst.notes) for inst in pm.instruments)
        dur = max((n.end for inst in pm.instruments for n in inst.notes), default=0)
        print(f"| {os.path.basename(f)} | {notes} | {dur:.2f} |")
    except Exception as e:
        print(f"| {os.path.basename(f)} | ERROR | ERROR |")
