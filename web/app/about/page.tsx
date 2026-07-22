export const metadata = { title: "À propos — FonBench" };

export default function AboutPage() {
  return (
    <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-10">
      <h1 className="mb-6 text-3xl font-bold tracking-tight">À propos</h1>
      <div className="space-y-4 leading-relaxed">
        <p>
          <strong>FonBench</strong> est un leaderboard ouvert pour la
          reconnaissance vocale automatique (ASR) du{" "}
          <strong>fongbe</strong>, langue gbè parlée par plusieurs millions de
          personnes au Bénin, au Togo et au Nigéria.
        </p>
        <p>
          Chaque modèle est évalué sur des benchmarks publics figés par
          révision, avec une normalisation de texte publiée et reproductible.
          Les métriques : <strong>WER</strong> (taux d&apos;erreur mots) et{" "}
          <strong>CER</strong> (taux d&apos;erreur caractères — important pour
          une langue tonale à diacritiques).
        </p>
        <p>
          Une même évaluation (modèle + révision + benchmark) n&apos;est
          jamais recalculée : le résultat est partagé entre tous, pour
          économiser les ressources GPU.
        </p>
        <p className="text-muted-foreground">
          Comment soumettre : connecte-toi avec Google ou GitHub, complète ton
          profil, attends l&apos;approbation d&apos;un admin, puis soumets
          l&apos;identifiant Hugging Face de ton modèle.
        </p>
      </div>
    </main>
  );
}
