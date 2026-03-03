# Automate de Reconnaissance Vocale (Speech Recognition Automaton)

## 1. Automate Principal — Pipeline de Reconnaissance en Temps Reel

```
┌─────────────────────────────────────────────────────────────────────────────┐
│          AUTOMATE DE RECONNAISSANCE VOCALE (Speech Recognition FSM)        │
│          Systeme deux passes : Vosk DNN-HMM + Modele de Langage 4-gram    │
└─────────────────────────────────────────────────────────────────────────────┘


                          ┌─────────────┐
                          │             │
                          │    INIT     │  S0: Chargement des modeles
                          │             │     - Modele acoustique (DNN-HMM)
                          └──────┬──────┘     - Modele de langage (4-gram)
                                 │            - Dictionnaire de prononciation
                                 │ modeles charges
                                 ▼
                          ┌─────────────┐
              ┌──────────→│             │
              │           │    IDLE     │  S1: Microphone ouvert
              │           │  (ATTENTE)  │     - Buffer audio vide
              │           │             │     - Reconnaisseur reinitialise
              │           └──────┬──────┘
              │                  │
              │                  │ trame audio recue
              │                  ▼
              │           ┌─────────────┐
              │           │             │
              │           │    VAD      │  S2: Detection d'Activite Vocale
              │           │ (DETECTION) │     - Energie > seuil ?
              │           │             │     - Comparer l'energie de la trame
              │           └───┬────┬────┘       au niveau de silence
              │               │    │
              │    energie <  │    │  energie >= seuil
              │    seuil      │    │  (parole detectee)
              │               │    │
              │               ▼    ▼
              │    ┌──────────┐    ┌──────────────┐
              │    │          │    │              │
              │    │ SILENCE  │    │   PAROLE     │  S3: Accumulation audio
              │    │          │    │  (SPEECH)    │     - Alimenter le decodeur
              │    └────┬─────┘    │              │       en donnees PCM
              │         │         └──┬───────┬───┘     - Mise a jour du
              │         │            │       │           treillis de Viterbi
              │         │  parole    │       │         - Resultat partiel
              │         │  continue  │       │ energie diminue
              │         │    ┌───────┘       │ (pause detectee)
              │         │    │               │
              │         │    │               ▼
              │         │    │        ┌──────────────┐
              │         │    │        │              │
              │         │    │        │    PAUSE     │  S4: Silence court
              │         │    │        │              │     - Compteur de trames
              │         │    │        │              │       silencieuses
              │         │    │        └──┬───────┬───┘     - trames < max_pause ?
              │         │    │           │       │
              │         │    │  parole   │       │ silence > max_pause
              │         │    │  reprend  │       │ (fin de l'enonce)
              │         │    │           │       │
              │         │    ▼           │       ▼
              │         │  ┌─────────┐   │  ┌──────────────┐
              │         │  │ PAROLE  │◄──┘  │              │
              │         │  │ (cont.) │      │  FIN ENONCE  │  S5: Finalisation
              │         │  └─────────┘      │              │     - vosk_final_result()
              │         │                   │              │     - Extraction N-best
              │         │                   └──────┬───────┘
              │         │                          │
              │         │                          │ N-best hypotheses
              │         │                          ▼
              │         │                   ┌──────────────┐
              │         │                   │              │
              │         │                   │  RESCORING   │  S6: Modele de Langage
              │         │                   │     LM       │     - Scorer chaque hyp.
              │         │                   │              │     - P = Pi P(wt|contexte)
              │         │                   └──────┬───────┘
              │         │                          │
              │         │                          │ meilleure hypothese
              │         │                          ▼
              │         │                   ┌──────────────┐
              │         │                   │              │
              │         │                   │   SORTIE     │  S7: Emission du texte
              │         │                   │  (OUTPUT)    │     - Afficher le resultat
              │         │                   │              │     - Reinitialiser
              │         │                   └──────┬───────┘
              │         │                          │
              └─────────┴──────────────────────────┘
                         reinitialisation & ecoute
```

## 2. Definition Formelle de l'Automate

```
A = (Q, Sigma, delta, q0, F)

Q     = {INIT, IDLE, VAD, PAROLE, PAUSE, FIN_ENONCE, RESCORING, SORTIE}
Sigma = {modeles_charges, trame_audio, silence, parole_detectee,
         pause_detectee, parole_reprend, fin_enonce, nbest_pret,
         texte_emis}
q0    = INIT
F     = {} (boucle continue jusqu'a interruption)
```

### Table de Transitions

| Etat actuel  | Entree              | Etat suivant | Action                                    |
|--------------|----------------------|--------------|-------------------------------------------|
| S0: INIT     | modeles_charges      | S1: IDLE     | Ouvrir le microphone                      |
| S1: IDLE     | trame_audio          | S2: VAD      | Calculer l'energie de la trame            |
| S2: VAD      | silence              | S1: IDLE     | Ignorer la trame                          |
| S2: VAD      | parole_detectee      | S3: PAROLE   | Alimenter le decodeur Vosk                |
| S3: PAROLE   | parole_continue      | S3: PAROLE   | Continuer le decodage Viterbi             |
| S3: PAROLE   | pause_detectee       | S4: PAUSE    | Demarrer le compteur de silence           |
| S4: PAUSE    | parole_reprend       | S3: PAROLE   | Reinitialiser le compteur                 |
| S4: PAUSE    | fin_enonce           | S5: FIN      | Appeler vosk_final_result()               |
| S5: FIN      | nbest_pret           | S6: RESCORE  | Extraire les N-best hypotheses            |
| S6: RESCORE  | meilleure_hyp        | S7: SORTIE   | Selectionner argmax score                 |
| S7: SORTIE   | texte_emis           | S1: IDLE     | Reinitialiser le reconnaisseur            |


## 3. Decodeur Vosk Interne (Detail de l'etat S3: PAROLE)

```
┌───────────────────────────────────────────────────────────────────────────┐
│  DECODEUR DNN-HMM VOSK (Kaldi nnet3 chain)                              │
│                                                                           │
│  Pour chaque trame audio (10ms, 25ms fenetre):                           │
│                                                                           │
│  ┌────────┐   ┌──────────┐   ┌──────────┐   ┌───────────┐   ┌────────┐  │
│  │  MFCC  │──→│ iVector  │──→│   DNN    │──→│  Viterbi  │──→│ N-best │  │
│  │ + CMN  │   │ adapta-  │   │  nnet3   │   │ sur WFST  │   │ extrac-│  │
│  │        │   │  tion    │   │ (chain)  │   │ (HCLr°Gr) │   │  tion  │  │
│  └────────┘   └──────────┘   └──────────┘   └───────────┘   └────────┘  │
│       │             │              │               │              │       │
│   13 coeff.    256-dim         ~6000          recherche       liste de    │
│   cepstraux    vecteur        senones        par faisceau    hypotheses   │
│   + CMN        locuteur     posterieurs      (beam search)   avec scores │
│                                                                           │
│  Composants WFST:                                                        │
│  H: Topologie HMM (etats → senones)                                     │
│  C: Dependance contextuelle (regroupement triphone)                      │
│  L: Lexique (phonemes → mots)                                           │
│  G: Grammaire/LM interne (sequences de mots)                            │
└───────────────────────────────────────────────────────────────────────────┘
```


## 4. Rescoring par Modele de Langage (Detail de l'etat S6)

```
┌───────────────────────────────────────────────────────────────────────────┐
│  RESCORING PAR MODELE DE LANGAGE 4-GRAM KNESER-NEY                       │
│                                                                           │
│  Entree: {h1, h2, ..., hN} hypotheses du N-best Vosk                    │
│                                                                           │
│  Pour chaque hypothese hi = (w1, w2, ..., wT):                           │
│                                                                           │
│                    T                                                      │
│    P_LM(hi) = 1/T SUM log P_KN(wt | wt-3, wt-2, wt-1)                  │
│                   t=1                                                     │
│                                                                           │
│  ou P_KN est la probabilite de Kneser-Ney lissee:                        │
│                                                                           │
│    P_KN(w|ctx) = max(c(ctx,w) - d, 0)     + lambda(ctx) * P_KN(w|ctx')  │
│                  ─────────────────────                                    │
│                       c(ctx)                                              │
│                                                                           │
│    d = facteur d'escompte (discount)                                     │
│    lambda = poids de backoff                                              │
│    ctx' = contexte raccourci (backoff)                                   │
│                                                                           │
│  Score combine:                                                           │
│    S(hi) = (1 - lambda) * P_vosk(hi) + lambda * P_LM(hi)                │
│    ou lambda = 0.8 (poids du modele de langage)                          │
│                                                                           │
│  Sortie: argmax S(hi)                                                    │
│              i                                                            │
└───────────────────────────────────────────────────────────────────────────┘
```


## 5. Pipeline Complete : Audio vers Texte

```
┌────────┐  16kHz   ┌────────┐  PCM     ┌────────────┐  N-best  ┌────────┐  texte
│        │  mono    │        │  chunks  │            │  hyp.   │        │  final
│  MIC   │────────→ │ ffmpeg │────────→ │  Vosk      │────────→│  LM    │────────→
│        │  16-bit  │ dshow  │  4000B   │  DNN-HMM   │         │ 4-gram │
│        │          │        │  (250ms) │  Decoder   │         │ Rescore│
└────────┘          └────────┘          └────────────┘         └────────┘

 Microphone       Conversion          Modele Acoustique      Modele de
 Realtek(R)       analogique →        Pre-entraine           Langage
                  numerique           (Kaldi nnet3)          (Entraine sur
                  PCM 16kHz                                  LibriSpeech LM
                                                             500K phrases)
```


## 6. Resultats Experimentaux

| Systeme                        | WER     | Precision | Methode                        |
|--------------------------------|---------|-----------|--------------------------------|
| Exp4: GMM-HMM custom (Ruby)   | 98.5%   | 1.5%      | Monophone, Baum-Welch, 5K utt  |
| Exp5: Vosk DNN-HMM seul       | 15.9%   | 84.1%     | nnet3 chain pre-entraine        |
| Exp6: Vosk + Notre LM 4-gram  | 15.0%   | 85.0%     | N-best rescoring, lambda=0.8    |

Le rescoring par notre modele de langage 4-gram a ameliore 12 enonces sur 50,
reduisant le WER de 15.9% a 15.0% (amelioration de 0.9% absolu).
