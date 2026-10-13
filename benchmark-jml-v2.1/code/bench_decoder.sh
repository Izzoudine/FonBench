#!/usr/bin/env bash
# D-BENCH-2, tableau B : décodage CPU des pilotes dont les logits test + dev-rapide sont prêts ($SORTIES/<pilote>/bench).
# Piste 1 : glouton vrai (faisceau 1, sans LM). Piste 2 : KenLM v2.1 du même espace (tonal ou sans tons), α/β réglés sur
# dev-rapide (grille fixe D-BENCH-2), puis UNE évaluation du test. Reprend là où il s'est arrêté ; tourne en boucle tant que
# des pilotes restent (attend les logits produits par le lot 100a). Arrêt : fichier $SORTIES/bench/STOP.
set -uo pipefail
source "$(dirname "$0")/../env.sh" >/dev/null
P=$CHANTIER/pipeline; N="nice -n 15"; PROC=${PROC:-5}
mkdir -p $SORTIES/bench
[ -f $SORTIES/kenlm-sans-tons-v21/lm-4g.bin ] || $N $PY $P/decoder.py lm --split $CHANTIER/split-v2.1 --kenlm-bin $KENLM_BIN --sortie $SORTIES/kenlm-sans-tons-v21
while [ ! -f $SORTIES/bench/STOP ]; do
  fait=0
  for B in $SORTIES/*/bench; do
    [ -f $B/test.npz ] && [ -f $B/dev-rapide.npz ] || continue
    [ -f $B/FIN ] && continue
    tonal=$(python3 -c "import json;print(int(json.load(open('$B/test.meta.json')).get('tonal',False)))")
    LM=$SORTIES/kenlm-tons-v21; [ "$tonal" = 1 ] || LM=$SORTIES/kenlm-sans-tons-v21
    echo "== $(date -u +%H:%M) $B (tonal=$tonal)"
    [ -f $B/resultat-test-glouton.json ] || $N $PY $P/decoder.py evaluer --logits $B/test.npz --glouton --faisceau 1 --processus $PROC || continue
    [ -f $B/balayage-dev-rapide.json ] || $N $PY $P/decoder.py evaluer --logits $B/dev-rapide.npz --lm $LM --balayage \
        --alphas 0.2 0.3 0.4 0.5 0.7 --betas -1.0 -0.5 0.0 0.5 --processus $PROC > $B/balayage.log 2>&1 || continue
    set -- $(python3 -c "import json;m=json.load(open('$B/balayage-dev-rapide.json'))['meilleur'];print(m['alpha'],m['beta'])")
    $N $PY $P/decoder.py evaluer --logits $B/test.npz --lm $LM --alpha $1 --beta $2 --processus $PROC && touch $B/FIN && fait=1
  done
  [ $fait = 1 ] || sleep 300
done
