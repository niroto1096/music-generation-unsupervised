import os
import torch
import numpy as np
from src.models.transformer import MusicTransformer
from src.generation.midi_export import save_roll_as_midi

def main():
    device = torch.device('cpu')
    model = MusicTransformer(vocab_size=92, d_model=256, nhead=8, num_layers=4, max_seq_len=256).to(device)
    
    ckpt = 'outputs/checkpoints/transformer_best.pt'
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
    
    model.eval()
    
    # Generate tokens
    with torch.no_grad():
        context = torch.tensor([[1]], dtype=torch.long).to(device) # BOS
        for _ in range(256):
            logits = model(context)
            next_token = logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
            context = torch.cat([context, next_token], dim=1)
            
    tokens = context[0].cpu().numpy()
    
    # Convert token sequence to a naive piano roll assuming each token advances 1 step
    # since we don't have advanced timeshift tokens. Length 256 gives ~ 16 bars @ 16 steps/bar
    roll = np.zeros((256, 88), dtype=np.float32)
    step = 0
    for t in tokens:
        if t >= 4 and t <= 91:
            roll[step, t - 4] = 1.0
            step += 1
        elif t == 3: # REST
            step += 1
        
        if step >= 256:
            break
            
    out_dir = 'outputs/generated_midis'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'survey_transformer.mid')
    save_roll_as_midi(roll, out_path, steps_per_bar=16, bpm=120.0, pitch_min=21)
    print(f"Saved {out_path}")

if __name__ == '__main__':
    main()
