#!/bin/bash
# Avalia no NSD-Imagery (branch imagery-migrate) um MindEye2 ridge-only ja treinado: aplicacao direta, sem ajuste.
#
#   scripts/run_imagery.sh <modelo> <hidden_dim> <blurry|noblurry> [ordem]
#   scripts/run_imagery.sh subj01_ridgeonly_5sess_4096blurry 4096 blurry
#
# ordem: como as colunas do desenho ligam-se aos itens, "alfabetica" (padrao) ou "pares"
# (ver mindeye_ridge/nsd_imagery.py). FROZEN_CKPT=<last.pth do ckpt de partida>, como no run_recon.sh.
# IMAGERY_DATA: pasta com betas_nsdimagery.hdf5, nsdgeneral.nii.gz e exp/ (padrao ~/nsd_imagery).
#
# Etapas (cada uma pulada se a saida existe):
#   1. teste do imagery  -> $IMAGERY_DATA/imagery_set_subj01_<ordem>.pt (24 amostras: conjuntos A e B x visao e imagetica)
#   2. reconstrucao e refinamento (recon_inference + enhanced_recon_inference com IMAGERY_SET)
#   3. metricas de cada (conjunto, condicao), nas reconstrucoes base e refinadas
# O modelo e lido de train_logs/<modelo>; as saidas ficam em results/evals/<modelo>_imagery e
# results/tables/<modelo>_imagery_*.csv (um symlink train_logs/<modelo>_imagery evita misturar com o teste do NSD).
set -e
set -o pipefail
source "$(dirname "$0")/common.sh"

MODELO="$1"; HD="${2:-4096}"; BL="${3:-blurry}"; ORDEM="${4:-alfabetica}"
[ -z "$MODELO" ] && { sed -n '2,17p' "$SELF"; exit 1; }
IM="${MODELO}_imagery"
IMAGERY_DATA="${IMAGERY_DATA:-$HOME/nsd_imagery}"
export IMAGERY_SET="$IMAGERY_DATA/imagery_set_subj01_${ORDEM}.pt"

[ -f "$IMAGERY_SET" ] || "$ENVP/bin/python" -c "
from mindeye_ridge import nsd_imagery
nsd_imagery.salva_teste('$IMAGERY_DATA', '$IMAGERY_SET', '$ORDEM')"

[ -e "$TRAIN_LOGS/$IM" ] || ln -s "$TRAIN_LOGS/$MODELO" "$TRAIN_LOGS/$IM"
# o symlink so existe durante a corrida: o site e as tabelas listam o que ha em train_logs/
trap '[ -L "$TRAIN_LOGS/$IM" ] && rm -f "$TRAIN_LOGS/$IM"' EXIT

echo "=== reconstrucao e refinamento: $IM (teste: $IMAGERY_SET) ==="
"$SCRIPTS/run_recon.sh" "$IM" "$HD" "$BL"

for CONJ_COND in "A:vis" "A:img" "B:vis" "B:img"; do
    for TIPO in all_recons all_enhancedrecons; do
        TAB="$TABLES/${IM}_${TIPO}_${CONJ_COND/:/_}.csv"
        if [ -f "$TAB" ]; then echo "=== $TAB ja existe ==="; continue; fi
        echo "=== metricas: $CONJ_COND $TIPO ==="
        IMAGERY_SUBSET="$CONJ_COND" "$ENVP/bin/python" -u etapas/final_evaluations.py \
            --model_name="$IM" --all_recons_path="$EVALS/$IM/${IM}_${TIPO}.pt" \
            --data_path="$DATA" --cache_dir="$DATA" --subj=1 \
            2>&1 | tee -a "$TRAIN_LOGS/$MODELO/imagery_evals.log"
    done
done
echo "=== pronto: $TABLES/${IM}_*.csv ==="
