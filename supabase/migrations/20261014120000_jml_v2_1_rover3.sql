-- ============================================================
-- FonBench — benchmark JML v2.1 : le vote JML prend son nom de modèle définitif (14/10/2026)
--   JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1 (dépôt privé, révision c81cbb36813b42c0bda66733d6ef92a401517b8a)
-- Mêmes fichiers que JaimeMaLangue/fon-meilleur-asr/modele-final-vote-v1 (empreintes SHA-256 vérifiées) : seuls le nom et
-- le lien changent, les chiffres sont identiques. Rejouable : ne touche que les lignes encore sous l'ancien nom.
-- ============================================================

do $$
declare
  ancien text := 'JaimeMaLangue/fon-meilleur-asr';
  nouveau text := 'JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1';
  rev text := 'c81cbb36813b42c0bda66733d6ef92a401517b8a';
begin
  update public.results set model_id = nouveau, model_revision = rev || '#rover3, LLM glouton (système de l''API)'
    where model_id = ancien and model_revision = 'modele-final-vote-v1#JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 glouton (API)';
  update public.results set model_id = nouveau, model_revision = rev || '#rover3, LLM faisceau 5 + KenLM'
    where model_id = ancien and model_revision = 'modele-final-vote-v1#JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 faisceau 5 + KenLM';
  update public.submissions set model_id = nouveau, model_revision = rev || '#rover3, LLM glouton (système de l''API)'
    where model_id = ancien and model_revision = 'modele-final-vote-v1#JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 glouton (API)';
  update public.submissions set model_id = nouveau, model_revision = rev || '#rover3, LLM faisceau 5 + KenLM'
    where model_id = ancien and model_revision = 'modele-final-vote-v1#JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 faisceau 5 + KenLM';
end $$;
