-- ============================================================
-- FonBench — « modèle de base » était un abus de langage
--
-- La catégorie regroupait douze modèles très différents sous une étiquette
-- fausse pour la plupart d'entre eux :
--
--   · facebook/wav2vec2-large-960h-lv60-self n'est pas un modèle de base,
--     c'est un système ASR complet entraîné sur 960 h d'anglais. Idem pour
--     hubert-large-ls960-ft (anglais) et wav2vec2-large-xlsr-53-french.
--     Les vrais modèles de base derrière eux ne sont pas au classement,
--     et ne peuvent pas y être : sans tête CTC ni vocabulaire, ils ne
--     transcrivent rien.
--
--   · L'interface affirmait qu'ils « n'ont jamais vu de fongbe ». Vérifié
--     dans les dépôts : mms-1b-l1107 et mms-1b-all embarquent bien un
--     `adapter.fon.safetensors`. Ils ont été entraînés sur du fongbe parmi
--     un millier d'autres langues — ce qui explique qu'ils dominent le
--     groupe (46,6 % et 54,3 %) là où mms-1b-fl102, sans adaptateur fon,
--     plafonne à 95,6 %.
--
-- La valeur `base` de model_kind est conservée (l'interface l'affiche
-- désormais « General-purpose »), mais le corpus d'entraînement de chacun
-- est renseigné précisément. Sources : champ `datasets` de la carte du
-- modèle et présence effective d'un adaptateur fongbe dans le dépôt.
--
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

-- Multilingues ayant vu du fongbe (adaptateur vérifié dans le dépôt)
update public.results set train_data = 'MMS-lab, 1107 languages incl. Fon'
 where model_id = 'facebook/mms-1b-l1107';
update public.results set train_data = 'MMS-lab + FLEURS + CV, incl. Fon'
 where model_id = 'facebook/mms-1b-all';

-- Multilingues sans fongbe
update public.results set train_data = 'FLEURS-102, no Fon'
 where model_id = 'facebook/mms-1b-fl102';
update public.results set train_data = 'Omnilingual ASR corpus'
 where model_id = 'facebook/omniASR-CTC-1B';
update public.results set train_data = '99 languages, no Fon'
 where model_id in ('openai/whisper-large-v3', 'openai/whisper-large-v3-turbo',
                    'openai/whisper-small');
update public.results set train_data = 'Granary, 25 European languages'
 where model_id = 'nvidia/parakeet-tdt-0.6b-v3';

-- Monolingues d'une autre langue
update public.results set train_data = 'LibriSpeech, 960 h English'
 where model_id in ('facebook/wav2vec2-large-960h-lv60-self',
                    'facebook/hubert-large-ls960-ft');
update public.results set train_data = 'English, distilled from Whisper'
 where model_id = 'distil-whisper/distil-large-v3';
update public.results set train_data = 'Common Voice, French'
 where model_id = 'facebook/wav2vec2-large-xlsr-53-french';

-- Filet : si un modèle générique passait entre les mailles, dire qu'on ne
-- sait pas plutôt que d'affirmer qu'il n'a pas vu de fongbe.
update public.results set train_data = null
 where model_kind = 'base' and train_data = 'aucun fongbe';
