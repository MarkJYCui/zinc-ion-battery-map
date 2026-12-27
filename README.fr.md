<p align="center">
  🌐 <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>Français</strong>
</p>

# Plateforme Autonome d'Accélération des Matériaux (MAP) pour les Batteries Zinc-Ion Aqueuses

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Web_App-FF4B4B.svg)](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Une plateforme de recherche interactive conçue pour aider les chercheurs en **batteries zinc-ion aqueuses (ZIB)** à cribler les additifs d'électrolyte issus de la littérature, planifier leurs expériences de formulation, préparer des plans de pipetage automatisés et analyser les données brutes de cycleurs de batteries — le tout au même endroit.

🌐 **Essayer l'application en ligne (aucune installation requise) :**  
👉 [Lancer sur Streamlit Community Cloud](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)

---

## 🚀 Guide rapide : Ce que vous pouvez faire en 5 onglets

Aucune expérience en programmation n'est requise pour utiliser cette plateforme. Tout fonctionne à travers une interface web interactive organisée en cinq onglets :

* **Onglet 1 — Exécution d'expérience automatisée (Mode Démo) :**  
  Cliquez sur **🚀 Lancer l'Expérience Autonome en Boucle Fermée** pour observer une démonstration complète d'un flux de recherche automatisé de bout en bout. La plateforme transfère un additif issu de la littérature, vérifie les limites de solubilité, conçoit une matrice expérimentale en plusieurs cycles, calcule les volumes de pipetage robotisé, analyse les données de cyclage et identifie la formulation d'électrolyte gagnante — en un seul clic et **100 % hors ligne**, sans avoir besoin de vos propres fichiers ni de clés API.
* **Onglet 2 — Recherche bibliographique et découverte d'additifs (Étape 1) :**  
  Recherchez des articles scientifiques évalués par des pairs (via Semantic Scholar et OpenAlex) ou importez des manuscrits PDF afin d'extraire automatiquement les additifs d'électrolyte testés, leurs concentrations optimales, les sels de zinc de référence et leurs mécanismes de protection. L'application crible ensuite des molécules candidates chimiquement similaires et calcule leurs limites de solubilité dans l'eau via RDKit afin que vous sachiez ce qui peut réellement être dissous au laboratoire.  
  > 💡 **Fortement recommandé pour l'Étape 1 — Utilisez une clé API Google Gemini gratuite :** Bien que la simulation d'optimisation en boucle fermée de l'Onglet 1, les calculs de solubilité/similarité RDKit, la planification DoE, les plans de pipetage OT-2 et l'analyse des données de cycleurs de l'Étape 3 fonctionnent **100 % hors ligne**, **l'obtention d'une clé API Google Gemini gratuite est fortement recommandée pour la recherche bibliographique et l'extraction PDF de l'Étape 1**. Les heuristiques hors ligne basées sur des expressions régulières ne constituent qu'un mode de secours basique et ne permettent pas d'extraire de manière fiable les électrolytes de base, les concentrations optimales et les mécanismes à partir d'articles scientifiques quelconques. Avec une clé API Gemini gratuite ([obtenez-en une en moins d'une minute sur Google AI Studio](https://aistudio.google.com/app/apikey)), la plateforme regroupe **5 articles par requête API** et propose **5 préréglages intégrés + un ID de modèle personnalisé** (**`gemini-3.5-flash-lite`** par défaut, **`gemini-3.1-flash-lite`** en secours gratuit, **`gemini-helium`**, **`gemini-4-neon`**, **`gemini-4-carbon`** ou un ID personnalisé) afin de préserver votre quota (voir le [Guide de configuration en 1 minute](#gemini-api-key) ci-dessous).
* **Onglet 3 — Formulation d'électrolytes et plan de pipetage (Étape 2) :**  
  Choisissez votre sel de zinc cible (tel que **ZnSO₄**, **Zn(OTf)₂** ou **ZnCl₂**) et générez une grille expérimentale équilibrée (Plan d'expériences / DoE) croisant la concentration d'additif et la molarité du sel. L'application calcule automatiquement les volumes exacts de solutions mères et d'eau (**µL**) à pipeter pour chaque flacon, exporte un protocole prêt à exécuter pour un robot manipulateur de liquides **Opentrons OT-2** et offre un **Studio d'Optimisation Bayésienne (BO) en laboratoire** interactif (incluant la saisie ou l'importation directe de valeurs **EIS** R<sub>ct</sub>/R<sub>s</sub> ajustées dans ZView ou RelaxIS avec le profil **Pré-criblage SIE**).
* **Onglet 4 — Analyse des données de cycleurs de batteries (Étape 3) :**  
  Importez directement un fichier unique ou un lot de données brutes provenant de **BioLogic** (`.mpr`, `.mpt`), **Neware**, **Landt**, **Arbin** ou **Excel/CSV** pour **cinq techniques électrochimiques prises en charge** (plus **`Auto-Detect`** avec garde-fou EIS intégré) :
  * Cellules symétriques **Zn||Zn** en mode galvanostatique (dépôt/dissolution, diagnostic des courts-circuits francs/doux/résistifs et de la passivation)
  * Demi-cellules asymétriques **Zn||Cu** ou **Zn||Ti** en mode galvanostatique (rendement coulombique et surtension de nucléation)
  * Cellules complètes **Zn||Cathode** en mode galvanostatique (rétention de capacité, rendement énergétique et détection de fin de vie/anomalies)
  * **Voltammétrie cyclique (CV)**
  * **Voltammétrie à balayage linéaire (LSV)** (fenêtre de stabilité électrochimique et courant de corrosion)
  * **Flux d'analyse multi-fichiers par lots :** Lors de l'analyse simultanée de plusieurs fichiers, l'Onglet 4 affiche en tête un **Résumé AQ du lot** doté d'exports par lots en un clic aux formats **Excel multi-onglets (`.xlsx`)** et **archive `.zip`**, un panneau interactif **Comparer tous les fichiers** superposant les courbes Plotly par technique partagée (avec sélecteur de technique pour les lots mixtes, sélection multiple de fichiers et bascules de mode d'affichage telles que surtension vs enveloppe de tension pour les cellules symétriques, ou capacité/rétention pour les cellules complètes), ainsi que des **pastilles d'inspection par fichier en un clic** pour examiner chaque cellule individuellement et transmettre ses résultats à l'optimisation bayésienne.
* **Onglet 5 — Rapport de synthèse et exportation (Étape 4) :**  
  Consultez la piste d'audit expérimentale complète, comparez côte à côte les formulations testées et téléchargez des rapports structurés aux formats **Word (`.docx`)**, **Excel (`.xlsx`)**, **Texte brut (`.txt`)** ou **HTML interactif** pour vos réunions d'équipe et la rédaction de manuscrits.

*(Remarque : L'ensemble de la plateforme dispose d'une **localisation trilingue complète** en **anglais**, **français** et **chinois simplifié** — reposant sur **1 306 clés de traduction vérifiées en parité** couvrant tous les onglets, graphiques Plotly interactifs, tableaux d'expériences BO, cartes de compatibilité multi-électrolytes et Delaney ESOL, infobulles, textes d'accessibilité `alt` et explications du moteur.)*

---

## 🔬 La vision : Vers un laboratoire autonome pour les batteries zinc-ion

Développer de meilleurs électrolytes pour les batteries zinc-ion aqueuses — afin de supprimer le dégagement d'hydrogène (HER), d'empêcher les courts-circuits dus aux dendrites de zinc et d'éviter la passivation de surface — nécessite traditionnellement des mois de travail manuel répétitif.

Ce projet a été conçu pour poser les bases logicielles fonctionnelles d'un **Laboratoire Autonome (Self-Driving Laboratory, SDL)** dédié à la découverte accélérée de matériaux. Dans un laboratoire entièrement autonome, l'ensemble du cycle de recherche fonctionne en boucle fermée continue :

```mermaid
flowchart TD
    A["<b>1. Revue bibliographique automatisée</b><br>Constituer une base structurée d'additifs et de mécanismes"] --> B
    B["<b>2. Planification expérimentale pilotée par les données (DoE)</b><br>Définir les plages de concentration et les volumes de pipetage"] --> C
    C["<b>3. Exécution robotisée et tests électrochimiques</b><br>Piloter les robots de pipetage (Opentrons OT-2) et les cycleurs"] --> D
    D["<b>4. Analyse automatique et optimisation multi-objectifs</b><br>Extraire les métriques de cyclage et enrichir l'Étape 2"]

    %% Boucle de rétroaction vers l'Étape 2
    D --"Nouvelles connaissances"--> B
```

Tandis que le **Mode Démo (Onglet 1)** illustre le fonctionnement complet de cette boucle fermée du début à la fin, les **Onglets 2, 3, 4 et 5** sont conçus pour que les chercheurs en laboratoire expérimental puissent utiliser chaque étape de manière indépendante dans leur travail quotidien dès aujourd'hui.

---

## 💡 Pourquoi utiliser cette application ? (Gain de temps et fiabilité scientifique)

### Comment elle vous fait gagner du temps au laboratoire
* **Moins de temps passé à éplucher des articles :** Extrayez rapidement les concentrations exactes d'additifs, les électrolytes de base, les densités de courant et les durées de vie depuis des PDF sans recopier manuellement des tableaux dans un tableur.
* **Fini les calculs manuels de dilution :** Convertit automatiquement les molarités cibles (**M** et **mM**) en tableaux de pipetage précis au microlitre près (**µL**) pour portoirs de 24 flacons ou microplaques 96 puits, tout en signalant les volumes inférieurs à **5 µL** où la précision de pipetage diminue.
* **Traitement instantané mono- et multi-fichiers :** Élimine des heures de manipulation sur tableur en lisant directement les fichiers natifs des cycleurs, en normalisant le courant et la capacité par la surface d'électrode, en superposant les courbes comparatives de plusieurs cellules et en exportant des graphiques prêts pour publication ainsi que des synthèses par lots multi-onglets en quelques secondes.

### Pourquoi vous pouvez faire confiance aux résultats (Fiabilité scientifique)
Les chercheurs expérimentaux souhaitent à juste titre s'assurer qu'un outil logiciel repose sur une véritable chimie et électrochimie plutôt que sur des approximations :

1. **Chémoinformatique de référence (RDKit et PubChem) — Aucune chimie « devinée » :**  
   Au lieu de demander à un chatbot IA de deviner des propriétés chimiques, cette plateforme utilise **RDKit** (la référence open source utilisée en recherche chimique et pharmaceutique) et **NCBI PubChem** pour vérifier les structures moléculaires, calculer la masse molaire et la polarité, et mesurer la similarité structurale via les empreintes de Morgan. Les limites de solubilité aqueuse sont calculées avec l'**équation ESOL de Delaney** évaluée par des pairs afin d'éviter de proposer des concentrations qui précipiteraient dans l'eau. *(Note sur le domaine d'applicabilité : le modèle de régression linéaire Delaney ESOL étant paramétré exclusivement pour les **molécules organiques neutres et non ioniques**, il est appliqué strictement dans ce domaine chimique ; les sels ioniques dissociés tels que le citrate de sodium ou le CTAB, les espèces zwitterioniques et les complexes inorganiques/métalliques sont affichés comme **N/A** plutôt qu'extrapolés.)*
2. **Extraction bibliographique appuyée par des preuves (inspirée de PaperQA2 et LeMat-Synth) :**  
   Chaque fois que l'application extrait d'un article une concentration d'additif ou une métrique de cyclage, elle doit également extraire la **citation textuelle exacte** issue du document et normaliser les unités de concentration (**mM**, **M**, **wt%**, **vol%**). Vous pouvez toujours vérifier la phrase d'origine directement dans le tableau.
3. **Règles chimiques intégrées spécifiques aux batteries zinc-ion :**  
   Le planificateur expérimental adapte les fenêtres d'exploration d'additifs selon le sel de zinc sélectionné (**ZnSO₄**, **Zn(OTf)₂**, **Zn(ClO₄)₂**, **Zn(TFSI)₂**, **ZnCl₂** ou **Zn(CH₃COO)₂**), plafonne les concentrations à **80 %** de la limite de solubilité aqueuse et réduit automatiquement de **50 %** les vitesses de pipetage de l'Opentrons OT-2 lors de la distribution d'électrolytes très visqueux comme **ZnCl₂** ou **Zn(TFSI)₂**.
4. **Algorithmes validés et diagnostic fiable des défaillances (basés sur cellpy et ampworks du NREL) :**  
   Le décodage des fichiers de cycleurs ainsi que l'analyse de capacité incrémentale (**dQ/dV**) et de tension différentielle (**dV/dQ**) s'appuient sur des bibliothèques open source éprouvées (**cellpy** et **ampworks** du NREL). Pour chaque mode galvanostatique, l'analyseur protège contre les artefacts de mesure susceptibles de biaiser l'optimisation bayésienne :
   * **Cellules symétriques (`Zn||Zn`) et suppression adaptative du repos :** Détecte automatiquement les courts-circuits francs par dendrites (**< 5 mV**), les **courts-circuits doux / effondrements de tension**, les **courts-circuits résistifs à courbe aplatie** (combinant une double ligne de base — locale et figée post-conditionnement — avec un score auto-normalisé de planéité de forme d'onde, tout en conservant la détection autonome par chute de tension **≥ 60 %** et en évitant les faux positifs lors d'un conditionnement SEI bénin) ainsi que les **pics de passivation par sous-produits** (**≥ 1,0 V**, robustes face aux pics de commutation isolés, à la dérive DC et aux faux déclenchements à faible courant). La détection adaptative des périodes de repos en circuit ouvert exclut les phases initiales et finales de repos de la **durée de vie active saine** afin que **t = 0** débute au passage réel et soutenu du courant.
   * **Contrôles qualité et diagnostic des cellules asymétriques (`Zn||Cu` / `Zn||Ti`) et complètes (`Zn||Cathode`) :** Écarte les faux scores par court-circuit franc, les demi-cycles terminaux incomplets, les anomalies de rendement coulombique/unités (**CE < 50 %** ou **> 105 %**), les chutes brutales, la perte de capacité sous 80 % de rétention (fin de vie) et les essais non viables afin que les cellules défaillantes ne gonflent jamais les scores BO.
   * **Prise en compte des cellules non défaillantes (`≥ 24 h` de cyclage actif minimum) :** Les cellules symétriques saines arrêtées avant défaillance sont considérées par l'optimiseur comme ayant survécu *au moins* pendant cette durée testée, plutôt que d'avoir échoué au moment de l'arrêt. Ce mécanisme s'active automatiquement dès que le cyclage actif atteint **`≥ 24 h`**, afin de ne pas surévaluer des essais préliminaires trop courts.
5. **Vérifiée par 643 contrôles qualité automatisés :**  
   Chaque calcul et flux d'interface de la plateforme — des descripteurs RDKit/ESOL, de la parité i18n EN/FR/ZH sur 1 306 clés et des dilutions de pipetage jusqu'aux graphiques comparatifs multi-fichiers, aux exports par lots, au diagnostic de court-circuit résistif à double ligne de base, à l'intégration des rendements coulombique/énergétique et au scoring BO avec prise en compte des cellules non défaillantes — est vérifié par **643 tests `pytest` réussis** (`tests/`), validés sur **Python 3.12**, **Streamlit 1.68** et **`google-genai` 3.12**.

---

## 🎛️ Guide en langage clair des contrôles de la barre latérale

Que vous soyez étudiant en laboratoire batteries ou nouvel utilisateur de la plateforme, voici le rôle concret de chaque commande du panneau latéral **MAP Control Center** :

### 1. Mode de fonctionnement (Operating Mode)
* **Mode Démo (données bibliographiques préchargées) :** Ouvre les **5 onglets**, préchargés avec des données de référence de la littérature ZIB, une sélection d'additifs et des campagnes de cyclage multi-cycles simulées. Tous les contrôles expérimentaux de la barre latérale y sont déverrouillés pour vous permettre d'ajuster le sel cible, l'additif ou les paramètres d'optimisation, de lancer une simulation complète en boucle fermée dans l'Onglet 1 et d'exporter des rapports complets dans l'Onglet 5.
* **Mode Expérimental Personnalisé (Custom Experiment Mode) :** Bascule l'interface vers un **espace de travail expérimental épuré en 3 onglets** (*Recherche bibliographique et découverte d'additifs*, *Formulation d'électrolytes et planification*, *Cyclage et analyse des défaillances*), et débloque automatiquement un 4e onglet **Dossier de Campagne BO & Exportation** dès que des observations d'optimisation bayésienne sont enregistrées. Les données de démonstration sont masquées afin de repartir d'une feuille blanche pour vos propres articles, PDF importés, molécules SMILES personnalisées et fichiers de cycleurs bruts.

### 2. Transfert de connaissances et configuration de formulation
En recherche sur les batteries, un additif est souvent découvert dans un électrolyte standard (comme **2 M ZnSO₄**), mais vous pouvez souhaiter le tester dans un autre système salin. Copier exactement la même concentration fonctionne rarement, car chaque sel modifie le comportement des molécules d'eau et des ions zinc.
* **Électrolyte cible à optimiser :** Choisissez le sel de zinc aqueux que vous souhaitez formuler au laboratoire :
  * **ZnSO₄** (*Sulfate de zinc, 2,0 M par défaut, plage 1,0–3,0 M*) — Sel de référence économique ; sujet à la passivation par des sous-produits de sulfate basique de zinc.
  * **Zn(OTf)₂** (*Triflate de zinc, 1,0 M par défaut, plage 0,5–2,5 M*) — Anions fluorés volumineux favorisant la formation de couches protectrices riches en **ZnF₂**, nécessitant généralement ~30 % d'additif organique en moins que **ZnSO₄**.
  * **Zn(ClO₄)₂** (*Perchlorate de zinc, 2,0 M par défaut, plage 1,0–3,5 M*) — Anions faiblement coordinants permettant une désolvatation rapide de **Zn²⁺** et de bonnes performances à fort régime ou basse température.
  * **Zn(TFSI)₂** (*Eau-dans-sel / WiSE, 4,0 M par défaut, plage 2,0–7,5 M*) — Électrolyte fluoré très concentré où la majorité de l'eau est déjà liée aux ions du sel, exigeant de plus faibles dosages d'additif.
  * **ZnCl₂** (*Chlorure de zinc, 5,0 M par défaut, plage 2,0–10,0 M*) — Électrolyte chlorure concentré et visqueux qui comprime la double couche électrique et requiert souvent des concentrations d'additif plus élevées.
  * **Zn(CH₃COO)₂** (*Acétate de zinc, 1,0 M par défaut, plage 0,5–2,5 M*) — Électrolyte doux tamponné en pH (**pH ≈ 5–6**) limitant naturellement le dégagement d'hydrogène.
* **Additif à tester (issu de la littérature) :** Sélectionnez un additif de référence dans la base préchargée (comme le *Tréhalose*, le *TEABr*, le *D-Sorbitol*, la *Thio-urée* ou le *Glucose*) à optimiser en Mode Démo.
* **Concentration rapportée (mM) et électrolyte de référence :** Indiquez la concentration optimale (ex. **15,0 mM**) et le sel d'origine (ex. **2 M ZnSO₄**) rapportés dans l'article source.  
  * **Pourquoi la mise à l'échelle des concentrations et le plafond ESOL de 80 % comptent :** D'abord, la plateforme ajuste la concentration rapportée à la hausse ou à la baisse selon les différences chimiques entre le sel de référence et votre sel cible. Ensuite, pour les **molécules organiques neutres et non ioniques**, elle calcule la solubilité théorique dans l'eau via l'**équation Delaney ESOL de RDKit** et impose un **plafond de sécurité strict à 80 % de la solubilité** (pour les sels ioniques, zwitterions ou complexes inorganiques hors du domaine ESOL, la saturation ESOL théorique s'affiche en **N/A** et la fenêtre d'exploration repose sur les bornes empiriques de mise à l'échelle par sel). Les sels de zinc concentrés laissant moins d'« eau libre » pour dissoudre les molécules organiques, rester sous 80 % de saturation empêche la précipitation ou la cristallisation de l'additif pendant le cyclage.

### 3. Optimisation automatisée et apprentissage actif
* **Cycles d'optimisation (1 à 4) :**
  * **1 cycle (criblage initial unique) :** Génère un premier lot unique de formulations à cribler dans votre fenêtre de concentration sûre.
  * **2 à 4 cycles (apprentissage actif en boucle fermée) :** Exécute une boucle autonome itérative. Le **Cycle 1** crible un ensemble initial de formulations ; puis les **Cycles 2, 3 et 4** analysent la durée de vie réelle et la perte de tension (surtension) de chaque cellule pour proposer automatiquement des formulations suivantes plus pertinentes et converger vers la meilleure recette.
* **Méthode de plan d'expériences (DoE) — Comment le Cycle 1 choisit les recettes :**
  * **Hypercube latin (LHS — Couverture uniforme) :** Découpe toute la plage sûre de concentration d'additif (**mM**) et de concentration de sel (**M**) en une grille régulière de type échiquier, en plaçant les échantillons de sorte qu'aucun couple de flacons ne partage la même ligne ou colonne. **Quand choisir LHS :** Idéal lorsque vous explorez un nouvel additif ou sel pour la première fois et souhaitez couvrir uniformément toute la carte des concentrations avec un nombre libre de flacons (**3 à 12**).
  * **Plan composite centré (CCD — Surface de réponse) :** Construit un motif géométrique structuré autour de votre recette issue de la littérature mise à l'échelle — en testant les **4 coins** du domaine (points factoriels), les **4 extrémités** le long des axes (points en étoile/axiaux) et des **points centraux répétés** au milieu. **Quand choisir CCD :** Idéal lorsque vous disposez déjà d'une concentration de référence fiable et souhaitez modéliser des relations non linéaires (par exemple trop peu d'additif ne bloque pas les dendrites, tandis que trop d'additif accroît la viscosité et la polarisation) afin d'identifier précisément l'optimum.
* **Formulations initiales (Lot 1 : 3–12) vs Formulations de suivi par cycle (1–6) :**
  * **Formulations initiales (3–12) :** Nombre de flacons d'électrolyte préparés et testés lors du Cycle 1 pour dresser la cartographie initiale.
  * **Formulations de suivi par cycle (1–6) :** *(Déverrouillé lorsque Cycles d'optimisation ≥ 2)* Nombre de nouveaux flacons guidés par IA préparés à chaque cycle suivant à partir des enseignements du cycle précédent.
* **Objectifs d'optimisation cibles (Mode Expérimental Personnalisé) :** Sélectionne la technique électrochimique et la paire d'objectifs optimisés par le moteur d'optimisation bayésienne en laboratoire :
  * **Zn||Zn Symétrique** *(Max Durée de Vie Active & Min Surtension)*
  * **Zn||Cu Asymétrique** *(Max −log₁₀(1−CE) & Min η Nucléation)*
  * **Cellule Complète** *(Max Rétention de Capacité & Max Efficacité Énergétique)*
  * **Pré-criblage SIE** *(Min log₁₀(R<sub>ct</sub>·A) & Min log₁₀(R<sub>s</sub>·A) — à partir de valeurs R<sub>ct</sub> et R<sub>s</sub> ajustées dans ZView/RelaxIS et saisies dans le Studio BO de l'Onglet 3)*
  * **Stabilité LSV** *(Max Fenêtre ESW & Min log₁₀(j<sub>corr</sub>))*
* **Priorité d'apprentissage actif (Active Learning Focus) :** *(Déverrouillé lorsque Cycles d'optimisation ≥ 2)* Détermine comment l'algorithme choisit les recettes suivantes après avoir observé le meilleur flacon du Cycle 1 :
  * **Amélioration la plus rapide (Fastest Improvement) :** Avance par pas plus audacieux dans la direction de la recette gagnante pour voir rapidement si des concentrations plus élevées ou plus faibles apportent des gains encore plus importants.
  * **Affinage (Refinement) :** Se concentre étroitement autour de la meilleure recette actuelle avec de petits pas de concentration afin de trouver précisément le point optimal.
  * **Équilibré (Balanced) :** Répartit les flacons de suivi entre l'exploration des zones intermédiaires non testées et une avancée modérée au-delà du meilleur résultat actuel.

### 4. Matériel et manipulation des liquides
* **Portoir du robot manipulateur de liquides (portoir 24 flacons vs microplaque 96 puits) :**
  * **Portoir 24 flacons (4 rangées A–D × 6 colonnes 1–6) :** Flacons en verre standard utilisés pour préparer des lots d'électrolyte plus volumineux (**1 000–5 000 µL**) destinés à l'assemblage de piles boutons ou cellules souples (*pouch cells*).
  * **Microplaque 96 puits (8 rangées A–H × 12 colonnes 1–12) :** Format haut débit adapté au criblage rapide en faibles volumes (**100–300 µL** par puits).
* **Volume cible d'électrolyte par flacon (µL, de 50 à 10 000 µL) :** Volume liquide final souhaité dans chaque flacon ou puits (par défaut **2 000 µL** pour un portoir 24 flacons ou **200 µL** pour une microplaque 96 puits). La plateforme calcule automatiquement les transferts exacts en microlitres (**µL**) de solution mère de sel, de solution mère d'additif et d'eau déionisée pour atteindre exactement ce volume cible.

---

## 💻 Exécuter l'application sur votre propre ordinateur

Si vous préférez exécuter la plateforme localement sur votre ordinateur plutôt qu'en ligne :

### Étape 1 : Installer Python
Assurez-vous que **Python 3.12** (version de référence testée ; compatible **Python 3.11+**) est installé depuis [python.org](https://www.python.org/downloads/). *(Sous Windows, cochez la case **« Add Python to PATH »** lors de l'installation.)* La pile logicielle principale est validée avec **Streamlit 1.68**, **`google-genai` 3.12** et **RDKit**.

### Étape 2 : Télécharger ce dépôt
Cliquez sur le bouton vert **« Code »** en haut de cette page GitHub et sélectionnez **« Download ZIP »** (puis décompressez le dossier sur votre ordinateur), ou clonez le dépôt avec Git :
```bash
git clone https://github.com/MarkJYCui/zinc-ion-battery-map.git
cd zinc-ion-battery-map
```

### Étape 3 : Installer les dépendances et lancer l'application
* **Sous Windows (le plus simple — lancement en un clic) :**  
  Double-cliquez simplement sur **`run_app.bat`** (ou faites un clic droit sur **`run_app.ps1`** puis exécutez avec PowerShell). Si un environnement Python est déjà prêt, l'application s'ouvrira directement dans votre navigateur web.
* **Installation manuelle (Windows, Mac ou Linux via le terminal / invite de commandes) :**  
  Ouvrez un terminal dans le dossier du projet et exécutez :
  ```bash
  # 1. Créer un environnement virtuel propre
  python -m venv .venv

  # 2. Activer l'environnement
  # Sous Windows :
  .venv\Scripts\activate
  # Sous Mac / Linux :
  source .venv/bin/activate

  # 3. Installer les bibliothèques scientifiques requises
  pip install -r requirements.txt

  # 4. Démarrer l'application
  streamlit run app.py
  ```
  L'application s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

### Optionnel : Analyse des données de cycleurs en ligne de commande (CLI)
Vous pouvez également analyser vos fichiers bruts de cycleurs directement depuis le terminal (génération de rapports JSON structurés et de tableaux de bord HTML Plotly autonomes) :
```bash
python -m analysis.analyzer_cli --file chemin/vers/fichier_cycleur.mpt --technique auto
```
* **Valeurs `--technique` prises en charge :** `auto` (par défaut), `galvanostatic_symmetric`, `galvanostatic_asymmetric`, `galvanostatic_full_cell`, `cv` et `lsv`.
* **Options de seuils et de polarité :** `--polarization-cutoff-v` (seuil de passivation symétrique en V, `1.0` par défaut), `--short-circuit-threshold-mv` (seuil de court-circuit franc en mV pour cellules symétriques/asymétriques, `5.0` par défaut) et `--plating-polarity` (`-1` ou `1`).

<a id="gemini-api-key"></a>

### 🔑 Obtenir une clé API Google Gemini gratuite en moins d'une minute (Fortement recommandé pour l'Étape 1)
> [!IMPORTANT]
> **Ce qui fonctionne 100 % hors ligne vs ce qui nécessite une clé API :**  
> La simulation d'optimisation en boucle fermée de l'Onglet 1 (**🚀 Lancer l'Expérience Autonome en Boucle Fermée**), les calculs RDKit de solubilité et de similarité moléculaire, la planification DoE, les plans de pipetage Opentrons OT-2 ainsi que toutes les analyses de cycleurs et exports de rapports de l'Étape 3 fonctionnent **100 % hors ligne**, sans aucune clé API.  
> En revanche, **une clé API Google Gemini gratuite est fortement recommandée pour la recherche bibliographique et l'extraction PDF de l'Étape 1**. Sans clé API, l'Étape 1 bascule sur des heuristiques regex hors ligne basiques, insuffisantes pour extraire de façon fiable les électrolytes de référence, les concentrations optimales ou les mécanismes dans des articles scientifiques variés.

Tout le monde peut obtenir une clé API Gemini gratuite en **moins d'une minute** (aucune carte bancaire requise) :
1. **Générer une clé gratuite :** Rendez-vous sur **[Google AI Studio (https://aistudio.google.com/app/apikey)](https://aistudio.google.com/app/apikey)**, connectez-vous avec n'importe quel compte Google et cliquez sur **« Create API key »**.
2. **Ouvrir la fenêtre de configuration à l'Étape 1 :** Dans l'application, ouvrez **Étape 1 : Recherche bibliographique et découverte d'additifs** et cliquez sur le bouton **🔑 Clé API Gemini** à côté de la barre de recherche.
3. **Coller et enregistrer :** Collez votre clé (`AIzaSy...`), choisissez parmi **5 préréglages intégrés + un ID de modèle personnalisé**, puis cliquez sur **Enregistrer la clé** :
   * **`gemini-3.5-flash-lite`** *(Par défaut — haut débit gratuit & payant pour l'extraction bibliographique)*
   * **`gemini-3.1-flash-lite`** *(Quota gratuit supplémentaire & secours automatique croisé)*
   * **`gemini-helium`** *(Modèle polyvalent rapide au quotidien pour une analyse approfondie de la chimie et des mécanismes)*
   * **`gemini-4-neon`** *(Raisonnement rapide de pointe — clé API Payante / Tier 1+)*
   * **`gemini-4-carbon`** *(Raisonnement approfondi phare — clé API Payante / Tier 1+)*
   * **ID de modèle personnalisé** *(ex. `gemini-4-hydrogen`, `gemma-4-31b-it`)*

   Comme l'application traite **5 articles par requête API** (cadencés à ≤ 15 req/min ≈ 75 articles/min), le criblage bibliographique préserve efficacement votre quota ; vérifiez vos limites actives RPM/RPD (Gratuit ou Payant) directement dans Google AI Studio.

*(Optionnel pour les installations locales : vous pouvez également enregistrer votre clé de manière permanente sur votre ordinateur en copiant `.env.example` vers `.env` et en définissant `GEMINI_API_KEY=your_api_key_here`.)*

---

## 🙏 Remerciements et attributions open source

La science et l'ingénierie progressent plus vite lorsque nous construisons sur les travaux de la communauté. Issu d'un parcours expérimental dans la recherche sur les batteries zinc-air et zinc-ion, le développement de cette plateforme a été rendu possible en combinant une expertise métier en électrochimie, des outils modernes de développement assisté par IA et la générosité de la communauté scientifique open source.

En particulier, cette plateforme adapte et s'appuie sur le code et les méthodologies de cinq projets scientifiques open source. Leurs textes de licence d'origine sont conservés dans le dossier [`third_party_licenses/`](third_party_licenses/) ainsi que dans les fichiers sources correspondants :

* **[ampworks](https://github.com/NREL/ampworks)** *(National Renewable Energy Laboratory / NREL, Licence BSD-3-Clause)* — Algorithmes d'analyse de capacité incrémentale (**dQ/dV**) et de tension différentielle (**dV/dQ**) (`analysis/processing/math_engine.py` ; licence dans [`third_party_licenses/ampworks_LICENSE.txt`](third_party_licenses/ampworks_LICENSE.txt)).
* **[cellpy](https://github.com/jepegit/cellpy)** *(jepegit et les développeurs de cellpy, Licence MIT)* — Décodage binaire des fichiers BioLogic `.mpr` et découpage/synthèse des cycles électrochimiques (`analysis/parsers/` et `analysis/processing/math_engine.py` ; licence dans [`third_party_licenses/cellpy_LICENSE.txt`](third_party_licenses/cellpy_LICENSE.txt)).
* **[ChemCrow](https://github.com/ur-whitelab/chemcrow-public)** *(White Lab, Licence MIT)* — Criblage de similarité moléculaire Morgan/Tanimoto via RDKit et résolution de structures chimiques PubChem (`discovery/similarity.py` et `discovery/pubchem_client.py` ; licence dans [`third_party_licenses/ChemCrow-LICENSE.txt`](third_party_licenses/ChemCrow-LICENSE.txt)).
* **[LeMat-Synth](https://github.com/LeMaterial/lematerial-llm-synthesis)** *(Équipe LeMaterial, Licence Apache 2.0)* — Schémas structurés d'extraction et de vérification de conditions de synthèse multi-articles (`discovery/domain_config.py` et `discovery/extractor.py` ; licence dans [`third_party_licenses/LeMat-Synth-LICENSE.txt`](third_party_licenses/LeMat-Synth-LICENSE.txt)).
* **[PaperQA2](https://github.com/Future-House/paper-qa)** *(FutureHouse, Licence Apache 2.0)* — Nettoyage de textes scientifiques, découpage, évaluation de pertinence et extraction fondée sur les citations (`discovery/extractor.py` ; licence dans [`third_party_licenses/PaperQA2-LICENSE.txt`](third_party_licenses/PaperQA2-LICENSE.txt)).

---

## 📄 Licence

Ce projet est distribué sous **licence MIT**. Les composants tiers adaptés dans ce dépôt restent régis par leurs licences respectives disponibles dans [`third_party_licenses/`](third_party_licenses/).