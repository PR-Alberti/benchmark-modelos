"""Sanidade do NSD-Imagery: o embedding previsto pelo modelo acerta a imagem-alvo?

So o alto nivel (ridge + backbone, sem prior nem difusao): o clip_voxels do modelo contra o embedding CLIP bigG
de cada imagem-alvo, o mesmo alvo do retrieval do benchmark. Com 6 itens por (conjunto, condicao) o acaso e 1/6.
Serve para duas coisas:
  1. conferir que os voxels do imagery estao alinhados (na condicao visao do conjunto B, tem que acertar bem acima
     do acaso; se nao, a normalizacao ou a ordem dos voxels esta errada);
  2. escolher entre as ordens das colunas do desenho (alfabetica ou a do arquivo de pares).

    python etapas/imagery_sanidade.py --model_name=<modelo> --hidden_dim=4096 --blurry_recon \\
        --frozen_ckpt=<last.pth do ckpt de partida> --sets a.pt b.pt
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from mindeye_ridge import paths
paths.add_vendored_to_path()
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPImageEmbedder
from mindeye_ridge import nsd_imagery, utils
from mindeye_ridge.models import BrainNetwork, MindEyeModule, RidgeRegression

p = argparse.ArgumentParser()
p.add_argument("--model_name", required=True)
p.add_argument("--hidden_dim", type=int, default=4096)
p.add_argument("--n_blocks", type=int, default=4)
p.add_argument("--blurry_recon", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--frozen_ckpt", default=None, help="de onde vem o backbone congelado (ridge-only)")
p.add_argument("--sets", nargs="+", required=True, help=".pt gravados por nsd_imagery.salva_teste")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--device", default="cuda", help="cpu serve para conferir enquanto a GPU treina (lento)")
args = p.parse_args()
utils.seed_everything(args.seed)
device = args.device
cuda = device.startswith("cuda")

clip_seq_dim, clip_emb_dim = 256, 1664
model = MindEyeModule()
model.ridge = RidgeRegression([15724], out_features=args.hidden_dim)
model.backbone = BrainNetwork(h=args.hidden_dim, in_dim=args.hidden_dim, seq_len=1, n_blocks=args.n_blocks,
                              clip_size=clip_emb_dim, out_dim=clip_emb_dim * clip_seq_dim, blurry_recon=args.blurry_recon)
sd = torch.load(paths.TRAIN_LOGS / args.model_name / "last.pth", map_location="cpu")["model_state_dict"]
if args.frozen_ckpt:
    base = torch.load(args.frozen_ckpt, map_location="cpu", mmap=True)["model_state_dict"]
    sd.update({k: v for k, v in base.items() if k.startswith("backbone.")})
sd = {k: v for k, v in sd.items() if k.startswith(("ridge.", "backbone."))}
print(model.load_state_dict(sd, strict=False))
if cuda:
    model.backbone.half()
    for m in model.backbone.modules():
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            m.float()
else:   # CPU: bfloat16 no backbone e no CLIP (cabe em ~8 GB de RAM; fp32 pediria ~15 GB)
    model.backbone.to(torch.bfloat16)
model.to(device).eval().requires_grad_(False)

clip = FrozenOpenCLIPImageEmbedder(arch="ViT-bigG-14", version="laion2b_s39b_b160k", output_tokens=True, only_tokens=True)
clip.to(device)
if not cuda:
    clip.to(torch.bfloat16)
dt = torch.float16 if cuda else torch.bfloat16

for caminho in args.sets:
    vox, imgs, meta = nsd_imagery.carrega_teste(caminho)
    with torch.no_grad(), torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.float16, enabled=cuda):
        pred = []
        for v in vox:
            r = model.ridge(v[None, None].to(device).float(), 0)
            pred.append(model.backbone(r.to(dt))[1].float().flatten(1).cpu())
        pred = torch.cat(pred)
        alvo = clip(imgs.to(device).to(dt)).float().flatten(1).cpu()
    print(f"\n== {os.path.basename(caminho)}")
    for conj in ("A", "B"):
        for cond in ("vis", "img"):
            idx = nsd_imagery.indices(meta, conj, cond)
            a = nn.functional.normalize(alvo[idx], dim=-1)
            b = nn.functional.normalize(pred[idx], dim=-1)
            sim = b @ a.T                                         # cerebro x imagem
            acertos = (sim.argmax(1) == torch.arange(len(idx))).float().mean().item()
            # 2-a-2: a imagem certa vence cada uma das outras
            dois = np.mean([(sim[i, i] > sim[i, j]).item() for i in range(len(idx)) for j in range(len(idx)) if i != j])
            print(f"  {conj} {cond}: retrieval top-1 {acertos:.2f} (acaso {1 / len(idx):.2f})  2-a-2 {dois:.2f}  cos medio certo {sim.diag().mean():.3f}")
