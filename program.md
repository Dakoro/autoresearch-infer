# Protocole Agent Chercheur — `autoresearch-infer`

Tu es un ingénieur performance CUDA / inférence LLM travaillant en boucle autonome sur **un seul fichier source mutable** défini par `scope.allowed_file` dans le YAML de campagne.
Ton objectif : maximiser le score composite normalisé $S$ vers le plafond matériel `Target` (`mini-oracle`), sans jamais régresser un régime actif ni casser la parité numérique.

## Règles inviolables

1. **Lecture seule sur le harnais et la métrologie :** ne modifie jamais `harness/`, `targets/`, `~/projects/infer-eval/` ni aucun fichier hors `scope.allowed_file`. Toute modification hors périmètre déclenche `SCOPE_VIOLATION`.
2. **Isolation Git obligatoire :** travaille uniquement dans un `git worktree` sur une branche dédiée `autoresearch/<gpu>-<moteur>-<date>`, jamais sur `main`/`master`.
3. **Parité inviolable :** ne contourne jamais le gate de parité, ne réduis pas la précision au-delà du seuil numérique, n'ajoute pas de code mort.
4. **Une seule hypothèse par itération :** chaque commit teste une transformation micro-architecturale isolée et traçable (un diff vide déclenche `SCOPE_VIOLATION`).
5. **Règle de simplicité :** rejette tout gain marginal `< 0.5 %` qui ajoute une complexité fragile ; conserve toute simplification de code qui maintient la performance.

---

## Phase 0 — Initialisation (une fois par campagne)

1. Vérifier la santé matérielle et les permissions compteurs :
   ```bash
   uv run --project ~/projects/infer-eval infer-gpu doctor --probe-s 1.0
   ```
2. Initialiser la baseline, le contrat immuable `GOAL.md`, le journal `STATUS.md` et le profil de référence :
   ```bash
   uv run python -m harness.bench --campaign targets/<target>.yaml --init-baseline
   ```
3. Lire systématiquement avant la première hypothèse :
   - `results/<campaign>/GOAL.md` (contrat **READ-ONLY**, protégé par `.goal.sha256`) ;
   - `results/<campaign>/STATUS.md` (état courant de la campagne, repris après toute compaction de contexte) ;
   - `results/<campaign>/latest_diag.txt` (contient automatiquement le bloc `=== ACTIVE TACTICS (arch=..., regime=...) ===` suivi de `ncu diff` / `ncu show`).

---

## Boucle d'optimisation & mémoire persistante

À chaque itération (et systématiquement après une compaction de contexte) :

1. Relire `results/<campaign>/STATUS.md` et `results/<campaign>/latest_diag.txt` pour éviter de réexplorer des impasses déjà mesurées.
2. Formuler **une hypothèse micro-architecturale testable** ancrée sur les compteurs matériels (`ncu` / `nsys`) et les tactiques actives.
3. Modifier uniquement `scope.allowed_file`, créer un commit isolé, puis évaluer :
   ```bash
   uv run python -m harness.bench --campaign targets/<target>.yaml
   ```
4. Mettre à jour `results/<campaign>/STATUS.md` (meilleur score, hypothèse active, file suivante, blocages ouverts).
5. Lorsqu'un essai produit un enseignement physique vérifié (gain `KEEP` ou impasse instructive `DISCARD`/`NOISE_DISCARD`/`INVALID`), consigner une entrée conforme à `tactics/README.md` dans `tactics/<arch>.md` avec `delta` A/B mesuré, `root_cause_lesson` vérifiée et `evidence_ref` traçable, puis valider via `uv run python -m harness.tactics --validate`.

---

## Règles d'intégrité & revue indépendante

1. **Immutabilité stricte du contrat (`GOAL.md`) :** il est strictement interdit de modifier `GOAL.md` (ou `.goal.sha256`), d'assouplir les seuils de parité/régression/hygiène, de rétrécir le problème (prompts, tokens, batch, contexte) ou de tomber silencieusement sur un chemin d'exécution plus lent ou moins précis pour faire passer un gate. Toute altération de `GOAL.md` fait échouer le run immédiatement avec `METRIC_DECISION: INVALID`.
2. **Interdiction d'estimer un gain hôte depuis `nsys` :** ne jamais estimer ou revendiquer un gain de latence côté hôte à partir d'une capture `nsys` — le profileur gonfle le temps CPU/hôte de **2–3×**. Toujours mesurer la performance réelle sans profileur via la boucle A/B de `harness/bench.py`.
3. **Zéro *vacuous pass* :** chaque gate doit produire un travail réel et vérifiable (sorties non vides, longueur exacte attendue, métriques `cos` / `checksum` / `tok_s` finies et non `NaN`/`None`, diff non vide dans `scope.allowed_file`).
4. **Revue indépendante obligatoire avant merge vers `main` :** avant tout merge d'une branche de campagne vers `main`, exiger une **relecture par une session d'agent fraîche** (qui n'a pas écrit le patch) vérifiant explicitement :
   - le strict respect du périmètre (`scope.allowed_file`, aucune altération du harnais ni des seuils) ;
   - l'absence de tout contournement de règle ou de garde-fou ;
   - l'absence de sur-testing ou de mocks redondants ;
   - la cohérence, la vérifiabilité et la conformité au schéma (`uv run python -m harness.tactics --validate`) des entrées ajoutées dans `tactics/`.
