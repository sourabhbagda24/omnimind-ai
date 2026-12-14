"""Build local checksum manifest after trusted training. Integrity, not authentication."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--artifacts',type=Path,default=Path('artifacts')); args=p.parse_args(); root=args.artifacts
files=['vision.npz','heldout.npz','language.npz','tiny_lora_adapters.npz','vision_report.json','language_report.json']
m={'release':'OmniMind AI 1.0.0','format':'numeric NPZ (allow_pickle=False) and JSON','sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files},'bytes':{n:(root/n).stat().st_size for n in files},'limitations':'Checksums detect accidental changes; not a signed supply-chain attestation.'}
(root/'manifest.json').write_text(json.dumps(m,indent=2))
