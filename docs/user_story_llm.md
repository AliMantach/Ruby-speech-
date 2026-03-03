# User Story : Interaction Developpeur-LLM dans la Conception du Systeme ASR

## 1. Diagramme Principal — Cycle de Developpement Assiste par LLM

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│              CYCLE DE DEVELOPPEMENT ASSISTE PAR LLM (Claude Code)                   │
│              Projet ASR — Du Concept a l'Implementation                              │
└─────────────────────────────────────────────────────────────────────────────────────┘


   DEVELOPPEUR                          LLM (Claude)                        SYSTEME
   ──────────                           ────────────                        ───────

       │                                     │                                │
       │  "Compare GMM-HMM vs DNN-HMM       │                                │
       │   pour un systeme ASR educatif"     │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │                                │
       │    Architecture modulaire proposee  │                                │
       │    + justifications techniques      │                                │
       │    + compromis performance/complexite│                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       │  DECISION: GMM-HMM (comprehensible, │                                │
       │  implementable from scratch)        │                                │
       │                                     │                                │
       ├─────────────────────────────────────┤                                │
       │          PHASE 1 : MFCC             │                                │
       ├─────────────────────────────────────┤                                │
       │                                     │                                │
       │  "Donne moi les equations MFCC      │                                │
       │   pre-emphasis, mel filterbank,     │                                │
       │   DCT, liftering, deltas"           │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │                                │
       │    Equations mathematiques:         │                                │
       │    y[n] = x[n] - 0.97*x[n-1]      │                                │
       │    H_m(k) = triangular filters      │                                │
       │    c[n] = DCT(log(filterbank))      │                                │
       │    delta = (c[t+2]-c[t-2]) / 10    │                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       │  "Implemente ces equations en Ruby" │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  lib/features/mfcc.rb│      │
       │                                     │  │  (Ruby pur)          │      │
       │                                     │  └──────────┬───────────┘      │
       │                                     │             │ ruby mfcc.rb     │
       │                                     │             │────────────────> │
       │  Verification: comparer les         │             │   MFCC 39-dim   │
       │  coefficients avec librosa (Python) │             │ <────────────── │
       │                                     │                                │
       │  "C'est trop lent, optimise en C    │                                │
       │   avec AVX2 et OpenMP"              │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  ext/mfcc_native.c   │      │
       │                                     │  │  (C + AVX2 + OpenMP) │      │
       │                                     │  └──────────┬───────────┘      │
       │                                     │             │                  │
       │  "Fais le binding Ruby vers C"      │             │                  │
       │ ──────────────────────────────────> │             │                  │
       │                                     │  ┌──────────┴───────────┐      │
       │                                     │──│  ruby_speech_native.c│      │
       │                                     │  │  rb_define_method(   │      │
       │                                     │  │   "mfcc_extract",..) │      │
       │                                     │  └──────────┬───────────┘      │
       │                                     │             │ ruby extconf.rb  │
       │                                     │             │ make             │
       │                                     │             │────────────────> │
       │                                     │             │   .so / .dll    │
       │  Verification: Ruby appelle C,      │             │ <────────────── │
       │  memes resultats, 10x plus rapide   │                                │
       │                                     │                                │
       ├─────────────────────────────────────┤                                │
       │          PHASE 2 : GMM-HMM          │                                │
       ├─────────────────────────────────────┤                                │
       │                                     │                                │
       │  "Explique Baum-Welch EM pour       │                                │
       │   GMM-HMM, equations E-step/M-step" │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │                                │
       │    E-step: gamma_t(j) = ...         │                                │
       │    M-step: mu_new = sum(gamma*x)/   │                                │
       │            sum(gamma)               │                                │
       │    Gaussian splitting: perturb mean │                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       │  "Implemente GMM, HMM, Trainer"     │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  lib/acoustic_model/  │      │
       │                                     │  │  gmm.rb, hmm.rb,     │      │
       │                                     │  │  trainer.rb (Ruby)    │      │
       │                                     │  └──────────┬───────────┘      │
       │                                     │             │                  │
       │  "WER a 98%, le GMM diverge"        │             │                  │
       │ ──────────────────────────────────> │             │                  │
       │                                     │                                │
       │    Diagnostic: min_variance trop    │                                │
       │    faible (1e-4 → 0.1), variances   │                                │
       │    s'effondrent a zero              │                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       │  "Optimise les hot paths en C"      │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  ext/gmm_native.c    │      │
       │                                     │  │  ext/viterbi_native.c│      │
       │                                     │  │  + Ruby C API binding│      │
       │                                     │  └──────────────────────┘      │
       │                                     │                                │
       ├─────────────────────────────────────┤                                │
       │       PHASE 3 : MODELE DE LANGAGE   │                                │
       ├─────────────────────────────────────┤                                │
       │                                     │                                │
       │  "Implemente un 4-gram Kneser-Ney   │                                │
       │   avec backoff, donne les formules" │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │                                │
       │    P_KN(w|ctx) = max(c-d,0)/c(ctx) │                                │
       │    + lambda(ctx) * P_KN(w|ctx')     │                                │
       │    d = n1/(n1+2*n2)                 │                                │
       │ <────────────────────────────────── │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  lib/language_model/  │      │
       │                                     │  │  ngram.rb (Ruby)     │      │
       │                                     │  │  50K vocab, 4-gram   │      │
       │                                     │  └──────────────────────┘      │
       │                                     │                                │
       │  "Le JSON met 18 min a charger,     │                                │
       │   fais un format binaire"           │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  ngram.bin.lm        │      │
       │                                     │  │  (binary, 67s load)  │      │
       │                                     │  └──────────────────────┘      │
       │                                     │                                │
       ├─────────────────────────────────────┤                                │
       │    PHASE 4 : VOSK DNN-HMM + FFI    │                                │
       ├─────────────────────────────────────┤                                │
       │                                     │                                │
       │  "Mon GMM-HMM donne 98% WER,       │                                │
       │   integre un modele pre-entraine    │                                │
       │   Vosk/Kaldi avec Ruby FFI"         │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  lib/vosk/vosk_ffi.rb│      │
       │                                     │  │  Fiddle::Importer    │      │
       │                                     │  │  (zero gem, stdlib)  │      │
       │                                     │  └──────────┬───────────┘      │
       │                                     │             │                  │
       │  "Le DLL ne charge pas sur Windows" │             │                  │
       │ ──────────────────────────────────> │             │                  │
       │                                     │                                │
       │    Fix: pre-charger libgcc,         │                                │
       │    libstdc++, libwinpthread DLLs    │                                │
       │    + chemins backslash Windows      │                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       │  "Ajoute le rescoring N-best avec   │                                │
       │   notre modele de langage 4-gram"   │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  Two-pass rescoring: │      │
       │                                     │  │  Vosk 10-best →      │      │
       │                                     │  │  LM score → argmax   │      │
       │                                     │  └──────────────────────┘      │
       │                                     │                                │
       │  Resultat: WER 15.9% → 15.0%       │                                │
       │                                     │                                │
       ├─────────────────────────────────────┤                                │
       │       PHASE 5 : GUI + DEMO          │                                │
       ├─────────────────────────────────────┤                                │
       │                                     │                                │
       │  "Fais une interface web GUI        │                                │
       │   pour la demo avec microphone"     │                                │
       │ ──────────────────────────────────> │                                │
       │                                     │  ┌──────────────────────┐      │
       │                                     │──│  web/index.html      │      │
       │                                     │  │  bin/asr_server.rb   │      │
       │                                     │  │  (TCPServer, zero gem│      │
       │                                     │  └──────────────────────┘      │
       │                                     │                                │
       │  "WEBrick n'existe plus en Ruby 3.4"│                                │
       │ ──────────────────────────────────> │                                │
       │                                     │                                │
       │    Fix: remplacement par TCPServer  │                                │
       │    raw avec parsing HTTP manuel     │                                │
       │ <────────────────────────────────── │                                │
       │                                     │                                │
       └─────────────────────────────────────┘                                │
```


## 2. Schema Synthetique — Boucle d'Interaction LLM

```
┌─────────────────────────────────────────────────────────────────────────┐
│          BOUCLE D'INTERACTION DEVELOPPEUR ←→ LLM (Claude Code)         │
└─────────────────────────────────────────────────────────────────────────┘

                    ┌───────────────────┐
                    │   DEVELOPPEUR     │
                    │   (Etudiant)      │
                    └────────┬──────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
     ┌──────────────┐ ┌───────────┐ ┌──────────────┐
     │   REQUETE    │ │  PROBLEME │ │ OPTIMISATION │
     │  CONCEPTION  │ │   / BUG   │ │   DEMANDEE   │
     │              │ │           │ │              │
     │ "Donne les   │ │ "WER=98%, │ │ "Trop lent,  │
     │  equations   │ │  pourquoi │ │  passe en C  │
     │  de MFCC"    │ │  ca marche│ │  avec AVX2"  │
     │              │ │  pas?"    │ │              │
     └──────┬───────┘ └─────┬─────┘ └──────┬───────┘
            │               │              │
            └───────────────┼──────────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │     LLM (Claude)    │
                 │                     │
                 │  - Analyse requete  │
                 │  - Lit le code      │
                 │  - Propose solution │
                 └──────────┬──────────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
              ▼             ▼             ▼
     ┌──────────────┐ ┌──────────┐ ┌──────────────┐
     │  EQUATIONS   │ │   CODE   │ │  DIAGNOSTIC  │
     │  FORMULES    │ │  GENERE  │ │  + FIX       │
     │              │ │          │ │              │
     │ P_KN(w|ctx)  │ │ mfcc.rb  │ │ min_var=0.1  │
     │ = max(c-d,0) │ │ gmm.rb   │ │ pre-load DLL │
     │   /c(ctx)... │ │ ngram.rb │ │ NUL not      │
     │              │ │ vosk_ffi │ │   /dev/null  │
     └──────┬───────┘ └────┬─────┘ └──────┬───────┘
            │              │              │
            └──────────────┼──────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  DEVELOPPEUR VERIFIE   │
              │                        │
              │  - Execute le code     │
              │  - Compare resultats   │
              │  - Valide ou corrige   │
              │  - Mesure WER/vitesse  │
              └────────────┬───────────┘
                           │
                    ┌──────┴──────┐
                    │             │
                    ▼             ▼
              ┌──────────┐ ┌──────────────┐
              │    OK    │ │  PROBLEME    │
              │ (valide) │ │  (boucle)    │
              └────┬─────┘ └──────┬───────┘
                   │              │
                   │              └──────── retour au LLM
                   ▼                       avec feedback
              Phase suivante
```


## 3. Pile Technologique — Architecture en Couches

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    INTERFACE UTILISATEUR                                 │
│                                                                         │
│   ┌─────────────────────────────┐  ┌─────────────────────────────────┐ │
│   │  Web GUI (index.html)       │  │  CLI (bin/*.rb)                 │ │
│   │  - Microphone + waveform    │  │  - recognize_vosk.rb            │ │
│   │  - Upload fichier           │  │  - recognize_vosk_mic.rb        │ │
│   │  - Historique resultats     │  │  - train_acoustic_model.rb      │ │
│   │  - Toggle Vosk / Vosk+LM   │  │  - train_language_model.rb      │ │
│   └─────────────┬───────────────┘  └──────────────┬──────────────────┘ │
│                 │  HTTP POST /recognize            │  ruby bin/...      │
├─────────────────┼──────────────────────────────────┼──────────────────── │
│                 ▼                                  ▼                    │
│              COUCHE SERVEUR (Ruby)                                      │
│                                                                         │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │  asr_server.rb — TCPServer brut (zero gem, pas WEBrick)       │   │
│   │  - Parsing HTTP manuel (multipart/form-data)                   │   │
│   │  - Routing: GET → fichiers statiques, POST → reconnaissance    │   │
│   │  - Threading: un thread par connexion client                   │   │
│   └────────────────────────────────┬───────────────────────────────┘   │
│                                    │                                    │
├────────────────────────────────────┼────────────────────────────────────┤
│                                    ▼                                    │
│              COUCHE RECONNAISSANCE (Ruby)                               │
│                                                                         │
│   ┌─────────────────────────┐    ┌─────────────────────────────────┐   │
│   │  PASSE 1: Vosk DNN-HMM │    │  PASSE 2: Rescoring LM 4-gram  │   │
│   │                         │    │                                 │   │
│   │  vosk_ffi.rb            │───>│  score_with_lm()               │   │
│   │  (Ruby Fiddle FFI)      │    │  S = (1-l)*Pvosk + l*Plm      │   │
│   │  → libvosk.dll          │    │  l = 0.8                       │   │
│   │  → vosk-model-small     │    │  → ngram.rb (Kneser-Ney)      │   │
│   │                         │    │  → ngram.bin.lm (1.2 GB)       │   │
│   │  Sortie: 10-best hyp.   │    │  Sortie: meilleure hypothese   │   │
│   └─────────────────────────┘    └─────────────────────────────────┘   │
│                                                                         │
│   OU (modele custom):                                                   │
│                                                                         │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│   │  MFCC 39-dim │─>│  GMM-HMM     │─>│  Viterbi     │─>│  Texte   │ │
│   │  mfcc.rb     │  │  gmm.rb      │  │  decoder.rb  │  │  final   │ │
│   │              │  │  hmm.rb      │  │  beam search │  │          │ │
│   └──────────────┘  │  trainer.rb  │  └──────────────┘  └──────────┘ │
│                     └──────────────┘                                    │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│              COUCHE NATIVE (C + AVX2 + OpenMP)                          │
│                                                                         │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │  ext/ruby_speech_native/              Ruby C API Extension      │  │
│   │                                                                  │  │
│   │  mfcc_native.c    ── FFT, mel filterbank, DCT, deltas          │  │
│   │  gmm_native.c     ── log_likelihood, responsibilities (AVX2)   │  │
│   │  viterbi_native.c ── embedded Viterbi alignment (OpenMP)       │  │
│   │  math_native.c    ── log_sum_exp, mean, variance               │  │
│   │                                                                  │  │
│   │  Compilation: ruby extconf.rb && make → ruby_speech_native.so  │  │
│   │  Speedup: ~10x par rapport au Ruby pur                         │  │
│   └─────────────────────────────────────────────────────────────────┘  │
│                                                                         │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │  ext/vosk/libvosk.dll          Bibliotheque Vosk pre-compilee  │  │
│   │                                                                  │  │
│   │  Chargee via Ruby Fiddle (stdlib, zero gem)                     │  │
│   │  Fonctions: vosk_model_new, vosk_recognizer_new,               │  │
│   │             vosk_recognizer_accept_waveform,                    │  │
│   │             vosk_recognizer_final_result                        │  │
│   └─────────────────────────────────────────────────────────────────┘  │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│              COUCHE DONNEES                                              │
│                                                                         │
│   ┌──────────────┐  ┌──────────────────┐  ┌──────────────────────┐    │
│   │  LibriSpeech │  │  CMU Dict        │  │  LM Text Corpus      │    │
│   │  dev-clean   │  │  134K words      │  │  500K phrases         │    │
│   │  .flac audio │  │  word → phones   │  │  LibriSpeech LM      │    │
│   └──────────────┘  └──────────────────┘  └──────────────────────┘    │
│                                                                         │
│   ┌──────────────────────────────────────────────────────────────────┐ │
│   │  ffmpeg — Conversion audio (FLAC/WAV/WebM → PCM 16kHz 16-bit)  │ │
│   └──────────────────────────────────────────────────────────────────┘ │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```


## 4. Chronologie du Projet — Interactions LLM

```
┌──────────────────────────────────────────────────────────────────────────┐
│         CHRONOLOGIE DES INTERACTIONS DEVELOPPEUR ←→ LLM                  │
└──────────────────────────────────────────────────────────────────────────┘

 PHASE 1: FONDATIONS                    REQUETES AU LLM
 ──────────────────                     ───────────────
 │
 ├── Architecture ASR ──────────────── "Compare GMM-HMM vs DNN pour ASR educatif"
 │     └── Decision: GMM-HMM            → Architecture modulaire proposee
 │
 ├── MFCC (Ruby) ───────────────────── "Equations MFCC: pre-emphasis, mel, DCT"
 │     └── lib/features/mfcc.rb          → Formules + implementation Ruby
 │
 ├── GMM (Ruby) ────────────────────── "Equations GMM, log-likelihood diagonal"
 │     └── lib/acoustic_model/gmm.rb     → Code Ruby avec optimisations
 │
 ├── HMM + Trainer (Ruby) ─────────── "Baum-Welch EM, forward-backward, Viterbi"
 │     └── lib/acoustic_model/           → Equations E-step/M-step + code
 │         trainer.rb, hmm.rb
 │
 └── N-gram LM (Ruby) ─────────────── "Kneser-Ney smoothing, backoff, perplexite"
       └── lib/language_model/ngram.rb   → Formules KN + implementation 4-gram
 │
 PHASE 2: OPTIMISATION C               REQUETES AU LLM
 ───────────────────────                ───────────────
 │
 ├── MFCC natif ────────────────────── "Traduis MFCC Ruby en C avec FFT iteratif"
 │     └── ext/mfcc_native.c             → Code C + extconf.rb
 │
 ├── GMM natif (AVX2) ─────────────── "Optimise GMM avec SIMD AVX2 intrinsics"
 │     └── ext/gmm_native.c             → Vectorisation 4-wide double
 │
 ├── Viterbi natif (OpenMP) ────────── "Parallelise Viterbi avec OpenMP"
 │     └── ext/viterbi_native.c          → #pragma omp parallel for
 │
 └── Ruby C API binding ───────────── "Fais les bindings rb_define_method"
       └── ruby_speech_native.c          → Integration transparente Ruby/C
 │
 PHASE 3: DEBUGGING                    REQUETES AU LLM
 ──────────────────                    ───────────────
 │
 ├── WER 98% ───────────────────────── "Pourquoi le modele ne converge pas?"
 │     └── Fix: min_variance 1e-4→0.1   → Diagnostic: variance collapse
 │
 ├── Features zero ─────────────────── "MFCC natif retourne tout zero"
 │     └── Fix: (short)NUM2INT→          → Bug: float samples tronques
 │         RB_FLOAT_TYPE_P + scale
 │
 └── DLL Windows ───────────────────── "Fiddle ne charge pas libvosk.dll"
       └── Fix: pre-load deps DLLs       → Dependances manquantes
 │
 PHASE 4: VOSK + RESCORING             REQUETES AU LLM
 ────────────────────────               ───────────────
 │
 ├── Vosk FFI ──────────────────────── "Integre Vosk avec Ruby Fiddle, zero gem"
 │     └── lib/vosk/vosk_ffi.rb          → Bindings Fiddle::Importer
 │
 ├── N-best rescoring ──────────────── "Combine Vosk N-best avec notre LM"
 │     └── S=(1-l)*Pvosk + l*Plm        → Algorithme two-pass + code
 │
 └── Evaluation ────────────────────── "Script d'evaluation WER LibriSpeech"
       └── exp5, exp6                    → 15.9% → 15.0% WER
 │
 PHASE 5: INTERFACE                     REQUETES AU LLM
 ─────────────────                      ───────────────
 │
 ├── Serveur web ───────────────────── "Serveur HTTP Ruby sans WEBrick (Ruby 3.4)"
 │     └── bin/asr_server.rb             → TCPServer brut + parsing HTTP
 │
 ├── GUI navigateur ────────────────── "Interface web avec microphone + waveform"
 │     └── web/index.html                → HTML/CSS/JS, MediaRecorder API
 │
 └── Automates ─────────────────────── "Diagramme FSM de reconnaissance vocale"
       └── docs/automate_reconnaissance  → Automate 8 etats + tables transitions
```


## 5. Types d'Interactions avec le LLM

```
┌────────────────────────────────────────────────────────────────┐
│           TYPOLOGIE DES REQUETES AU LLM                        │
└────────────────────────────────────────────────────────────────┘

  ┌─────────────────────┐
  │  1. CONCEPTION       │  "Compare GMM-HMM vs DNN-HMM"
  │     ARCHITECTURALE   │  "Quelle architecture pour ASR educatif?"
  │     (~15% requetes)  │  → Choix raisonnes avec justifications
  └──────────┬──────────┘
             │
  ┌──────────▼──────────┐
  │  2. SPECIFICATION    │  "Donne les equations de Kneser-Ney"
  │     ALGORITHMIQUE    │  "Formules Baum-Welch E-step/M-step"
  │     (~25% requetes)  │  → Equations mathematiques detaillees
  └──────────┬──────────┘
             │
  ┌──────────▼──────────┐
  │  3. IMPLEMENTATION   │  "Implemente MFCC en Ruby"
  │     CODE             │  "Traduis en C avec AVX2"
  │     (~30% requetes)  │  "Fais les bindings Ruby/C"
  │                      │  → Code fonctionnel + tests
  └──────────┬──────────┘
             │
  ┌──────────▼──────────┐
  │  4. DEBUGGING        │  "WER=98%, pourquoi?"
  │     DIAGNOSTIC       │  "Le DLL ne charge pas"
  │     (~20% requetes)  │  "Features MFCC sont zero"
  │                      │  → Diagnostic + correctif
  └──────────┬──────────┘
             │
  ┌──────────▼──────────┐
  │  5. DOCUMENTATION    │  "Diagramme d'automate FSM"
  │     PRESENTATION     │  "README pour le professeur"
  │     (~10% requetes)  │  → Documents structures
  └─────────────────────┘
```
