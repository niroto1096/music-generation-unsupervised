import pretty_midi
import glob
import os
import math
from collections import Counter

print("| File Name | Duration (s) | NPS | Pitch Entropy |")
print("|---|---|---|---|")

results = {'ae': [], 'vae': [], 'transformer': []}

for f in sorted(glob.glob('outputs/generated_midis/*.mid')):
    try:
        pm = pretty_midi.PrettyMIDI(f)
        notes = []
        for inst in pm.instruments:
            notes.extend(inst.notes)
            
        dur = max((n.end for n in notes), default=0)
        nps = len(notes) / dur if dur > 0 else 0
        
        pitches = [n.pitch for n in notes]
        counts = Counter(pitches)
        entropy = 0.0
        if len(notes) > 0:
            for count in counts.values():
                p = count / len(notes)
                entropy -= p * math.log2(p)
                
        fname = os.path.basename(f)
        print(f"| {fname} | {dur:.2f} | {nps:.2f} | {entropy:.2f} |")
        
        if 'task1' in fname: model_type = 'ae'
        elif 'task2' in fname: model_type = 'vae'
        elif 'task3' in fname: model_type = 'transformer'
        else: continue
            
        # Optimization Target: Exactly midway between human range 4-8.
        distance_from_human = abs(nps - 6.0) 
        results[model_type].append((distance_from_human, fname, nps, entropy))
    except Exception as e:
        print(f"| {os.path.basename(f)} | ERROR | ERROR | ERROR |")

print("\n### Selection Advice (Closest to 4-8 Human NPS Range):")
for mtype, tracks in results.items():
    if not tracks: continue
    best_track = min(tracks, key=lambda x: x[0])
    print(f"*   **{mtype.upper()} Best Pick**: `{best_track[1]}` (NPS: {best_track[2]:.2f}, Entropy: {best_track[3]:.2f})")
