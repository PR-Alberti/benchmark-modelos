"""NSD-Imagery (Kneeland et al., CVPR 2025, arXiv 2506.06898) no formato do benchmark.

Uma sessao extra de 7T do subj01 do NSD, com 12 runs e tres conjuntos de estimulos, cada um com 6 itens:

  A  simples    (barras e cruzes)
  B  complexos  (5 cenas do shared1000 + 1 obra de arte, shared0000)
  C  conceituais (palavras: sem imagem de referencia, ficam fora do teste de imagens)

e tres tipos de run: visao (vis), atencao (att, nao usada aqui) e imagetica (img, duas por conjunto).
Ordem das 12 runs, conferida no `designmatrixGLMsingle.mat`:

  0 visA  1 attA  2 imgA  3 visB  4 attB  5 imgB  6 visC  7 attC  8 imgC  9 imgA  10 imgB  11 imgC

Os 720 betas do `betas_nsdimagery.hdf5` estao na ordem cronologica dos ensaios (run por run, por onset).

Os voxels seguem o `betas_all_subj01_fp32_renorm.hdf5` do MindEye2 (`dataset_creation.ipynb`): mascara
`nsdgeneral` (valor 1, 15.724 voxels no subj01) achatada em ordem C sobre (81, 104, 83), com z-score por voxel
dentro da sessao (aqui, as 720 respostas da sessao de imagery).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CONJUNTOS = ("A", "B", "C")
# tipo e conjunto de cada run do designmatrixGLMsingle
RUNS = [("vis", "A"), ("att", "A"), ("img", "A"),
        ("vis", "B"), ("att", "B"), ("img", "B"),
        ("vis", "C"), ("att", "C"), ("img", "C"),
        ("img", "A"), ("img", "B"), ("img", "C")]
COLUNA_IMG = {"A": 18, "B": 24, "C": 30}   # primeira coluna do desenho de cada conjunto nas runs de imagetica
ESCALA_BETAS = 300.0                        # os betas int16 do NSD valem 300 x o valor real


def zscore_sessao(betas: np.ndarray) -> np.ndarray:
    """z-score por voxel sobre os ensaios (StandardScaler do dataset_creation.ipynb: ddof=0)."""
    media = betas.mean(0, keepdims=True)
    desvio = betas.std(0, keepdims=True)
    desvio = np.where(desvio == 0, 1.0, desvio)
    return ((betas - media) / desvio).astype(np.float32)


def carrega_betas(hdf5: str | os.PathLike, mascara_nii: str | os.PathLike) -> np.ndarray:
    """(720, n_voxels) float32 renormalizado, na ordem dos voxels do betas_all_subj01_fp32_renorm.hdf5."""
    import h5py
    import nibabel as nib
    mascara = nib.load(str(mascara_nii)).get_fdata() == 1          # (81, 104, 83)
    with h5py.File(hdf5, "r") as f:
        b = f["betas"][:]                                         # (720, 83, 104, 81): eixos invertidos
    b = b.astype(np.float32).transpose(0, 3, 2, 1) / ESCALA_BETAS  # (720, 81, 104, 83)
    if b.shape[1:] != mascara.shape:
        raise ValueError(f"betas {b.shape[1:]} x mascara {mascara.shape}")
    return zscore_sessao(b.reshape(len(b), -1)[:, mascara.reshape(-1)])


def pares(pair_list_mat: str | os.PathLike) -> list[dict]:
    """Os 6 itens de um conjunto, na ordem do arquivo: indice, alvo (png ou palavra) e letra de cue."""
    import scipy.io as sio
    linhas = sio.loadmat(pair_list_mat)["pair_list"]
    return [{"indice": int(l[0].item()), "alvo": str(l[1][0]), "cue": str(l[2][0])} for l in linhas]


def tabela_ensaios(desenho: list[np.ndarray], cues: dict[str, list[str]], ordem: str = "alfabetica") -> list[dict]:
    """Um dicionario por ensaio, na ordem cronologica (a dos 720 betas).

    desenho: o `stimulus` do designmatrixGLMsingle (12 matrizes tempo x 36 colunas).
    cues:    letras de cue de cada conjunto na ordem do arquivo de pares.
    ordem:   como as 6 colunas de um conjunto se ligam aos itens: "alfabetica" (a ordem das letras de cue,
             como nas matrizes visX_dm/imgX_dm) ou "pares" (a ordem do arquivo de pares).
    """
    ensaios = []
    for run, (tipo, conj) in enumerate(RUNS):
        x = np.asarray(desenho[run])
        for t in np.where(x.sum(1) > 0)[0]:
            col = int(np.argmax(x[t]))
            if tipo == "att":
                ensaios.append(dict(run=run, tempo=int(t), tipo=tipo, conjunto=conj, item=None, cue=None))
                continue
            j = col if tipo == "vis" else col - COLUNA_IMG[conj]
            letras = sorted(cues[conj]) if ordem == "alfabetica" else cues[conj]
            ensaios.append(dict(run=run, tempo=int(t), tipo=tipo, conjunto=conj, item=j, cue=letras[j]))
    return ensaios


def carrega_imagem(caminho: str | os.PathLike, lado: int = 224) -> np.ndarray:
    """(3, lado, lado) float32 em [0, 1]: recorte central quadrado e reducao, como as imagens do NSD."""
    from PIL import Image
    im = Image.open(caminho).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((lado, lado), Image.BICUBIC)
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def monta_teste(dados: str | os.PathLike, ordem: str = "alfabetica") -> dict:
    """O teste do imagery no formato do benchmark.

    dados: pasta com betas_nsdimagery.hdf5, nsdgeneral.nii.gz e exp/ (os arquivos de nsddata/experiments/nsdimagery).
    Devolve um dicionario com
      voxels   (N, n_voxels)  media das repeticoes de cada (conjunto, condicao, item), renormalizada
      imagens  (N, 3, 224, 224) a imagem alvo (so A e B; o conjunto C nao tem imagem: fica fora)
      meta     N dicionarios: conjunto, condicao, item, cue, alvo, n_ensaios
    A ordem e conjunto, condicao (vis, img), cue.
    """
    import scipy.io as sio
    dados = Path(dados)
    exp = dados / "exp"
    desenho = list(sio.loadmat(exp / "designmatrixGLMsingle.mat")["stimulus"][0])
    itens = {c: pares(exp / f"{c}_pair_list.mat") for c in CONJUNTOS}
    ensaios = tabela_ensaios(desenho, {c: [i["cue"] for i in itens[c]] for c in CONJUNTOS}, ordem)
    betas = carrega_betas(dados / "betas_nsdimagery.hdf5", dados / "nsdgeneral.nii.gz")
    if len(ensaios) != len(betas):
        raise ValueError(f"{len(ensaios)} ensaios no desenho, {len(betas)} betas")

    voxels, imagens, meta = [], [], []
    for conj in ("A", "B"):                       # C nao tem imagem alvo
        por_cue = {i["cue"]: i for i in itens[conj]}
        for cond in ("vis", "img"):
            for cue in sorted(por_cue):
                idx = [k for k, e in enumerate(ensaios) if e["conjunto"] == conj and e["tipo"] == cond and e["cue"] == cue]
                if not idx:
                    raise ValueError(f"sem ensaios: {conj} {cond} {cue}")
                alvo = por_cue[cue]["alvo"]
                voxels.append(betas[idx].mean(0))
                imagens.append(carrega_imagem(exp / "rawtargetimages" / f"set{conj}" / alvo))
                meta.append(dict(conjunto=conj, condicao=cond, item=por_cue[cue]["indice"], cue=cue, alvo=alvo, n_ensaios=len(idx)))
    return dict(voxels=np.stack(voxels).astype(np.float32), imagens=np.stack(imagens).astype(np.float32), meta=meta)


def salva_teste(dados: str | os.PathLike, saida: str | os.PathLike, ordem: str = "alfabetica") -> dict:
    import torch
    t = monta_teste(dados, ordem)
    torch.save({"voxels": torch.from_numpy(t["voxels"]), "imagens": torch.from_numpy(t["imagens"]), "meta": t["meta"]}, saida)
    return t


def carrega_teste(caminho: str | os.PathLike):
    """(voxels, imagens, meta) do arquivo gravado por salva_teste."""
    import torch
    t = torch.load(caminho)
    return t["voxels"], t["imagens"], t["meta"]


def indices(meta: list[dict], conjunto: str | None = None, condicao: str | None = None) -> list[int]:
    return [i for i, m in enumerate(meta)
            if (conjunto is None or m["conjunto"] == conjunto) and (condicao is None or m["condicao"] == condicao)]
