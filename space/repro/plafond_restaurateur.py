import os, sys, torch
CHARLM = os.environ.get('CHARLM_DIR', './charlm')
sys.path.insert(0, CHARLM)
sys.path.insert(0, os.path.join(CHARLM, 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fon_tok import FonTokenizer, acoustic, detonalize, tons_par_voyelle
import train_charlm as TC
from eval_restauration import restaurer
from fonbench_eval import accumulate, finalize, new_counters
from datasets import load_dataset

tok = FonTokenizer()
ds = load_dataset('JMLdata/fon-test-v1', split='test',
                  revision='b1c2db22604e76763cd850c2b473e80bd84b4059',
                  token=os.environ['HF_TOKEN'])
N = 400
refs = list(ds.select(range(N))['transcription'])
dets = [detonalize(acoustic(t)) for t in refs]
nv = [sum(1 for c in d if c in TC.VOYELLES) for d in dets]

def mesure(nom, hyps):
    c = new_counters(); accumulate(c, refs, hyps); m = finalize(c)
    print(f"  {nom:34s} WER_ton {m['wer_ton']*100:6.2f} %  T-WER {m['twer']*100:7.2f} %"
          f"  WER_seg {m['wer_seg']*100:6.2f} %")
    return m

print(f'Reference PARFAITE detonalisee, {N} enonces\n')
mesure('sans restauration', dets)
for nom_ck, chemin in (('gros (10,9 M)', os.path.join(CHARLM, 'charlm-v1/charlm-best.pt')),
                       ('petit (1,9 M)', os.path.join(CHARLM, 'restaurateur-petit/charlm-tons-1.9M.pt'))):
    ck = torch.load(chemin, map_location='cpu')
    sd = ck['model']
    d = sd['emb.weight'].shape[1]
    nl = len({k.split('.')[2] for k in sd if k.startswith('trunk.layers.')})
    lm = TC.CharLM(d=d, n_layers=nl, n_heads=max(1, d // 64), ffn=d * 4).to(TC.DEVICE)
    try:
        lm.load_state_dict(sd)
    except Exception as e:
        print(f'  {nom_ck} : chargement impossible ({str(e)[:60]})'); continue
    lm.eval()
    print(f'\n{nom_ck} — d={d}, {nl} couches, '
          f'{sum(p.numel() for p in lm.parameters())/1e6:.1f} M parametres')
    with torch.inference_mode():
        mesure('  canal tout-NA (texte seul)',
               restaurer(lm, dets, [[TC.CANAL['NA']] * n for n in nv], tok, batch=32))
        mesure('  canal ORACLE (vrais tons)',
               restaurer(lm, dets,
                         [[TC.CANAL[k] for k in tons_par_voyelle(acoustic(t))] for t in refs],
                         tok, batch=32))
