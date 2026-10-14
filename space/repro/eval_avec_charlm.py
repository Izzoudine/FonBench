'''fon-ctc-afrihubert : tete tonale + restaurateur charlm (mode B).

Leur systeme complet en trois etages : tete caracteres -> texte detonalise,
tete tonale -> une classe par voyelle, puis un LM caractere qui RAFFINE ces
classes en tenant compte du contexte. Le canal du mode B recoit exactement
les predictions de la tete tonale, agregees a la voyelle.

Mesure prealable, sur reference parfaite detonalisee : avec un canal
non informatif, ce restaurateur ne fait passer le WER_ton que de 44,58 % a
42,20 %. Autrement dit il n ajoute presque rien depuis le texte seul — tout
son apport vient du canal acoustique. Il ne peut donc pas servir aux modeles
qui n emettent aucun ton.
'''
import json, os, sys, time, torch
CHARLM = os.environ.get('CHARLM_DIR', './charlm')
sys.path.insert(0, CHARLM)
sys.path.insert(0, os.path.join(CHARLM, 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_charlm as TC
from eval_restauration import restaurer
from fonbench_eval import accumulate, finalize, new_counters
from evaluate import decode_audio
import eval_fon_ctc_tons as E
from fon_tok import CLASSES_TONALES, FonTokenizer
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download

CK = sys.argv[1] if len(sys.argv) > 1 else 'fon-ctc-v1.0-averaged.pt'
LIM = int(os.environ.get('LIMIT', '0'))
T = os.environ['HF_TOKEN']
tok = FonTokenizer()

lm = TC.CharLM().to(TC.DEVICE)
lm.load_state_dict(torch.load(os.path.join(CHARLM, 'charlm-v1/charlm-best.pt'),
                              map_location='cpu')['model']); lm.eval()

sha = HfApi(token=T).model_info(E.DEPOT).sha
ck = torch.load(hf_hub_download(E.DEPOT, CK, token=T), map_location='cpu',
                weights_only=False)
d = ck['model']['char_head.weight'].shape[1]
m = E.FonCTCModel(E.ARCHIS[d], ck['model']['char_head.weight'].shape[0] - 1,
                  ck['model']['tone_head.weight'].shape[0] - 1)
m.load_state_dict(ck['model'], strict=False); m = m.to(E.__dict__.get('DEVICE', 'cuda')).eval()

ds = load_dataset('JMLdata/fon-test-v1', split='test',
                  revision='b1c2db22604e76763cd850c2b473e80bd84b4059', token=T)
if LIM: ds = ds.select(range(LIM))
ds = ds.cast_column('audio', Audio(decode=False))

refs, dets, canaux, listes, audio_s, compute_s = [], [], [], [], 0.0, 0.0
for row in ds:
    try: wav = decode_audio(row['audio'])
    except Exception: continue
    x = E.normalize_wav(torch.from_numpy(wav)).unsqueeze(0).cuda()
    t0 = time.time()
    with torch.inference_mode(): ch, th = m(x)
    compute_s += time.time() - t0; audio_s += len(wav) / 16000.0
    ci, ti = ch.argmax(-1)[0].tolist(), th.argmax(-1)[0].tolist()
    det = tok.ctc_decode(ci)
    classes = [CLASSES_TONALES[i - 1] for i, _ in zip(*E.ctc_reduire(ti))
               if 0 < i <= len(CLASSES_TONALES)]
    nv = sum(1 for c in det if c in TC.VOYELLES)
    # Canal = predictions de la tete tonale, completees en NA si trop courtes.
    can = [TC.CANAL.get(classes[k], TC.CANAL['NA']) if k < len(classes)
           else TC.CANAL['NA'] for k in range(nv)]
    refs.append(row['transcription']); dets.append(det); canaux.append(can)
    listes.append(classes)

pos = [E.restaurer_positionnel(d_, cl)[0] for d_, cl in zip(dets, listes)]
with torch.inference_mode():
    raff = restaurer(lm, dets, canaux, tok, batch=32)

res = {}
for nom, hyps in (('sans tons', dets), ('tete tonale', pos),
                  ('tete tonale + charlm', raff)):
    c = new_counters(); accumulate(c, refs, hyps); mm = finalize(c); res[nom] = mm
    print(f"  {nom:24s} WER {mm['wer']*100:6.2f} %  CER {mm['cer']*100:6.2f} %  "
          f"WER_seg {mm['wer_seg']*100:6.2f} %  WER_ton {mm['wer_ton']*100:6.2f} %  "
          f"T-WER {mm['twer']*100:7.2f} %")
print(json.dumps({'checkpoint': CK, 'model_revision': f'{sha}:{CK}',
                  'rtfx': round(audio_s / compute_s, 3),
                  'eval_seconds': round(compute_s, 1),
                  'model_params': sum(p.numel() for p in m.parameters()),
                  'architecture': m.encoder.config.model_type,
                  'base_model': E.ARCHIS[d], 'variantes': res}, indent=1,
                 ensure_ascii=False))
