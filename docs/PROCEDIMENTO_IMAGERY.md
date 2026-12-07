# Procedimento: migrar o benchmark para imagética (branch `imagery-migrate`)

> **Para o Claude no computador do laboratório.** Este arquivo é a ordem de serviço completa. Execute as
> etapas na ordem, sem pedir confirmação para o que está decidido aqui. Pergunte ao Pedro só o que estiver
> marcado como **[PERGUNTAR]** ou o que contradisser o que você encontrar na máquina. Siga o `CLAUDE.md` do
> repositório (autor `PR-Alberti`, nunca co-autoria do Claude). Os commits desta tarefa vão **nesta branch**,
> não na `main`.

Origem: tarefa "Migrar pro imagery (nsd imagery e avid)" da semana 23–27/11/2026 no Notion.

## 1. Objetivo

**Escopo reduzido (07/12/2026):** treinar com **5 sessões** do subj01 do NSD, nos padrões do benchmark, e
avaliar no **NSD-Imagery** (aplicação direta, sem ajuste). Só isso: sem 1/10/20/40 sessões e **sem AVID**
(as seções sobre AVID, ajuste por sujeito e curvas por sessões do plano anterior foram descartadas).

A pergunta: quanto do desempenho de percepção (teste de 1.000 imagens do NSD) sobrevive na imagética.

## 2. Decisões já tomadas (não reabrir)

| Item | Decisão |
|---|---|
| Treino | **de novo, nesta branch**, 5 sessões (as 5 primeiras do subj01, `src/experimentos.py`) |
| MindEye1 | `subj01_me1_5sess` (com low-level) e `subj01_me1_5sess_semlowlevel` (mesmo checkpoint de alto nível) |
| MindEye2 | as duas variantes: com low-level (`..._4096blurry`) e sem (`..._prior`) |
| Total | 3 treinos (MindEye1 alto nível + low-level, MindEye2 x2) → 4 modelos avaliados |
| NSD-Imagery | aplicação direta, mesmo sujeito, mesma máscara `nsdgeneral` |
| Métricas | todas as do benchmark (`src/etapas/final_evaluations.py`) + as semânticas/de legenda que o repositório já calcula |

## 3. Preparar a máquina

Siga o [NOVO_COMPUTADOR.md](NOVO_COMPUTADOR.md) pelo **caminho A** (`setup/bootstrap.sh`, ~130 GB; é o único
que traz MindEye1, reconstrução e métricas). Reserve **~250 GB** de disco: 200 GB do setup, ~17 GB do MindEye1 treinado, os MindEye2 e o NSD-Imagery.

```bash
git clone https://github.com/PR-Alberti/benchmark-modelos.git && cd benchmark-modelos
git checkout imagery-migrate
setup/bootstrap.sh --check && setup/bootstrap.sh
~/envs/fmri/bin/python -m unittest discover -s tests      # tem que dar OK antes de seguir
```

Rode tudo dentro de `tmux`. Registre no fim deste arquivo (seção 9) a máquina, a GPU e a data.

## 4. Etapa 1: treinos de 5 sessões no NSD (percepção)

```bash
SESSOES="5" scripts/run_me1_sessoes.sh                 # MindEye1, com e sem low-level
SESSOES="5" scripts/run_sessoes_intermediarias.sh      # MindEye2, com e sem low-level
```

Cada script retoma de onde parou. **Critério de pronto:** os 4 modelos aparecem no site
(`results/site/index.html`) com retrieval e métricas no teste de 1.000 imagens, e os números batem com os do
README da `main` para 5 sessões (±2 pontos percentuais). Se não, **pare e avise o Pedro**.

## 5. Etapa 2: NSD-Imagery

### 5.1 Dados

NSD-Imagery: Kneeland et al., CVPR 2025, [arXiv 2506.06898](https://arxiv.org/abs/2506.06898). Uma sessão
extra de 7T nos sujeitos do NSD, com condições **visão** e **imagética** (e atenção, que não entra) sobre três
conjuntos de estímulos: **simples** (6 formas geométricas), **complexos** (5 cenas do shared1000 + 1 obra de
arte) e **conceituais** (6 palavras; na visão eles ficam de fora). Betas GLMsingle no mesmo formato do NSD
(`betas_fithrf_GLMdenoise_RR`, 1,8 mm).

1. O acesso é pelo termo do NSD (o Pedro já aceitou). Os arquivos ficam no bucket público
   `s3://natural-scenes-dataset/`. Ache a pasta do imagery com
   `aws s3 ls --no-sign-request s3://natural-scenes-dataset/` (e no manual do NSD). **Não foi verificado** o
   caminho exato: descubra, anote aqui e baixe só o do **subj01** (betas da sessão de imagery, o arquivo de
   design/condições e os estímulos).
2. Confira se o artigo tem código de pré-processamento para o formato do MindEye (procure no GitHub do
   MedARC-AI e do Reese Kneeland por "imagery"). Se existir, use-o e cite o commit aqui.

### 5.2 Montar o teste no formato do benchmark

Escreva `src/mindeye_ridge/nsd_imagery.py` (com teste em `tests/`) que entregue, para o subj01:

- os voxels do `nsdgeneral` na **mesma ordem e normalização** do `betas_all_subj01_fp32_renorm.hdf5` (leia em
  `nsd_data.py`/`setup/` como o "renorm" foi feito e aplique igual, por run/sessão);
- uma tabela de ensaios: estímulo, conjunto (simples/complexo/conceitual), condição (visão/imagética),
  repetição;
- a imagem alvo de cada estímulo em 224×224 (para os conceituais, a imagem de referência do artigo; se não
  houver, eles ficam só nas métricas de legenda/semânticas);
- a **média das repetições** por estímulo e condição (como o teste do NSD faz com as 3 repetições).

Sanidade obrigatória: nos 5 estímulos complexos tirados do shared1000, o embedding previsto pelo modelo de 5
sessões na condição **visão** tem que acertar o retrieval bem acima do acaso. Se não acertar, a normalização
ou a ordem dos voxels está errada: corrija antes de seguir.

### 5.3 Avaliar os 4 modelos

Para cada modelo (MindEye1 com/sem low-level, MindEye2 com/sem) e cada (conjunto × condição):

1. embedding previsto (alto nível) e, quando houver, latente do low-level;
2. reconstrução com o mesmo pipeline do modelo (MindEye2: `recon_inference` + refinamento; MindEye1:
   Versatile Diffusion com/sem img2img), 1 amostra por estímulo (o benchmark usa 1);
3. métricas: PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP, EffNet-B, SwAV, correlação cerebral
   (`final_evaluations.py`) e as de legenda/semânticas que o repositório já tem para o modelo;
4. **identificação 2-a-2** dentro de cada conjunto (o protocolo do artigo, já que são só 6 estímulos por
   conjunto: o retrieval entre 300 do benchmark não se aplica); retrieval top-1 entre os 18 como extra.

Saídas: `results/imagery/nsd_imagery/<modelo>/` (reconstruções, embeddings) e
`results/tables/imagery_nsd_<modelo>.csv`, uma linha por (conjunto, condição), mais uma tabela resumo
`results/tables/imagery_nsd_resumo.csv`.

## 7. Entregáveis

1. Os 4 modelos de 5 sessões treinados e avaliados no teste do NSD (no site).
2. `results/tables/imagery_nsd_resumo.csv`.
3. Uma seção "Resultados" no fim deste arquivo com a tabela principal e 3–5 frases do que se vê.
4. Commits nesta branch, um por etapa concluída. **Não** abra PR para a `main` sem o Pedro pedir.

## 8. Quando parar e perguntar

- os números de 5 sessões não reproduzem (seção 4);
- o retrieval de sanidade do NSD-Imagery fica no acaso (seção 5.2) e você não acha a causa em ~2 h;
- o download do NSD-Imagery pede login, ou o caminho no S3 não existe;
- o disco vai passar de 90%.

## 9. Registro da execução

_(preencher: máquina, GPU, datas, caminhos dos dados, desvios do plano)_
