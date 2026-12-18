# Diario del progetto (Traccia C)

Cronologia di **cosa abbiamo fatto, perché (ipotesi) e cosa ne è uscito (risultati dai log)**. Si aggiorna dopo ogni passo. Il dettaglio tecnico delle ipotesi sta in [PROPOSAL_IT.md](PROPOSAL_IT.md). I numeri ufficiali stanno nel ledger della proposta, e qui sono riportati con il nome della run.

Regole: ogni numero viene da un log (`runs/<run>/metrics.jsonl` o `train.log`). I risultati negativi si scrivono. Le run sulla 3070 Ti sono **solo sviluppo**: non sono risultati della Traccia C sulla 3090.

---

## 2026-11-20 / 21 — Scelta della traccia

- **Fatto:** letto il materiale del corso (README, `docs/TRACKS.md`, `docs/PROTOCOL.md`, AGENTS.md).
- **Decisione:** **Traccia C**. Obiettivo: raggiungere la CE di validazione ≤ 3,0081611946 più in fretta su una RTX 3090, entro 2.999.910.400 token.
- **Osservazione chiave:** la reference storica attraversa il target solo all'ultima valutazione (3,00845 all'update 18.250, 3,00816 al 18.310). Il margine è minuscolo.

## 2026-11-22 / 23 — Misure senza GPU e strumentazione

- **Ipotesi da controllare:** dove si perde tempo?
- **Fatto e risultati:**
  - M1: la costruzione dei candidati del softmax campionato su CPU costa ≈0,2 ms per microbatch → **scartata** come collo di bottiglia.
  - M2: il calo storico di throughput all'update ~7.000 **non** è dovuto al cambio di miscela, ma a un fattore della macchina.
  - M4: l'attenzione vale ≈7–8% del calcolo, Muon ≈1% → idee su kernel di attenzione e Muon messe da parte.
- **Implementato:** strumentazione della Traccia C (`target.pt`, timer, log dell'ambiente, `scripts/profile.sh`), documentata in `proposal/INSTRUMENTATION.md`.
- **Ipotesi in ordine:** H1 graph break + CUDA graphs, H2 costo di `max-autotune`, H3 checkpoint asincroni.

## 2026-11-24 / 25 — Letture e nuove ipotesi

- **H4 aggiunta** (Hägele et al. 2024, arXiv:2405.18392): cooldown con forma 1−√ invece che lineare. Implementata come `--decay-shape` in `train.py` (default `linear`), con il controllo che la forma cambi solo all'inizio del cooldown.
- **Protocollo economico:** si prova H4 come *ramo* ripreso da `stage1_end.pt`, rifacendo solo il cooldown.
- **Aggiunte:** H6 (microbenchmark dei backend di loss già presenti), D1 MFU, D2 gradient noise scale.
- **Scartate, con motivazione in proposta:** multi-token prediction, sequence-length warmup, batch più grande.

## 2026-11-25 — Pilot locale M7 (3070 Ti, WSL2, 120 update)

- **Ipotesi:** H1 si regge su molti graph break attorno all'attenzione.
- **Risultati** (`runs/pilot_local_3070ti_b`):
  - un solo graph break (quello voluto di Liger) e 8 ricompilazioni di Muon;
  - ≈38,7k tok/s;
  - `aten::mm` ≈64% del tempo CUDA, FlashAttention ≈11%;
  - compilazione ≈105 s.
- **Decisione:** **H1 indebolita**, H2 piccola, **H4 diventa l'esperimento principale atteso**.
- **Problema risolto:** errore `nvcc` di Inductor in WSL, dovuto al PATH di Windows → si usa un PATH solo Linux.

## 2026-11-26 — Organizzazione del team

- **Decisione del team:** run di riferimento sulla 3090; poi idee in parallelo, una per flag; mini run sulla 3070 Ti prima del join; poi la run grande.
- **Fatto:** [GUIDA_TEAM.md](GUIDA_TEAM.md), `scripts/pilot_local.sh` (mini run uguale per tutti) e `scripts/compare_pilots.py` (confronto dai log).
- **Verifica:** `pilot_local.sh` provato con 12 update. Due run uguali differiscono di ~2e-5 nella loss: la GPU non è perfettamente deterministica.

## 2026-11-26 — Primo tentativo della run locale da 1 ora (fallito)

- **Obiettivo:** avere numeri di riferimento locali e provare H4.
- **Progetto:**
  - nuovo sottoinsieme di 138M token (`data/local_1h_138m`, 282 MB, ≈22 min di preparazione);
  - 840 update con le proporzioni della ricetta: stage 1 588, miscela da 420, cooldown lineare 252.
- **Risultato** (`local1h-baseline-frozen`): l'intera VM WSL si è bloccata all'update 420, durante il salvataggio di `mix_start.pt` (file troncato). Nessun errore nei log; è servito riavviare il PC.
- **Ipotesi sulla causa:** memoria, perché WSL non ha limiti impostati. **Non verificata.**

## 2026-11-27 — Baseline locale e H4 (seed 1337)

- **Ipotesi H4:** il cooldown 1−√ abbassa la loss prima e la CE finale è più bassa.
- **Fatto:** baseline rifatta senza `.wslconfig`, con la memoria registrata da Windows. Nessun blocco; memoria minima libera su Windows 7,3 GB.
- **Risultati:**

  | Run | CE finale | Note |
  |---|---:|---|
  | `local1h_baseline` (lineare, senza interruzioni) | 3,8941 | |
  | `local1h_h4_sqrt` (ramo 1−√ da `stage1_end.pt`) | 3,9315 | meglio solo a 600–650 (≈−0,005), poi sempre peggio |
  | `local1h_lin_branch` (ramo lineare di controllo) | 3,8940 | differenza massima dalla baseline 0,0001 |

- **Cosa ne ricaviamo:**
  1. Ripartire da `stage1_end.pt` è fedele: il rumore del resume è ≤ 0,0001.
  2. Su questa scala H4 **peggiora** la CE finale di +0,0375 (circa 370 volte il rumore del resume). Un solo seed, però.
- **Decisione:** confermare con altri due seed e cercare una spiegazione o un rimedio prima di scartare H4.

## 2026-11-27 — Conferma con altri seed e test del meccanismo (in corso)

- **Ipotesi da controllare:**
  - (a) il peggioramento di H4 si ripete con seed diversi? Il seed cambia l'inizializzazione e l'ordine dei dati.
  - (b) **meccanismo:** se 1−√ perde perché abbassa il LR troppo presto in un modello ancora poco allenato, allora `1-square`, che tiene il LR alto più a lungo, dovrebbe fare **meglio** del lineare. Se invece anche `1-square` peggiora, conta "qualsiasi forma diversa dal lineare", non il momento in cui scende il LR.
- **Lanciato alle 17:43** (`~/seeds.sh` in WSL), in sequenza:
  1. seed 42: baseline + ramo 1−√;
  2. seed 2024: baseline + ramo 1−√;
  3. seed 1337: ramo `1-square`.
- **Risultati:**
  - **Seed 42** (19:16): baseline lineare 3,9002, ramo 1−√ 3,9378 → **+0,0376**. Seed 1337: +0,0374. Stesso andamento: 1−√ è meglio fino all'update 675 (≈−0,005 a 625), peggio dal 700 in poi.
  - **Seed 2024** (20:48): baseline lineare 3,8967, ramo 1−√ 3,9327 → **+0,0360**. Stesso andamento (meglio fino a 675, peggio dal 700).
  - **Sintesi sui 3 seed:**

    | Seed | Lineare | 1−√ | Differenza |
    |---|---:|---:|---:|
    | 1337 | 3,8941 | 3,9315 | +0,0374 |
    | 42 | 3,9002 | 3,9378 | +0,0376 |
    | 2024 | 3,8967 | 3,9327 | +0,0360 |
    | **media ± dev. std** | | | **+0,0370 ± 0,0009** |

    La differenza tra seed della sola baseline va da 3,8941 a 3,9002, cioè 0,006. Il peggioramento di H4 è circa 6 volte questa variazione, ed è stabile entro ±0,001.
  - **Conclusione (a):** **confermato.** Nel nostro regime locale il cooldown 1−√ peggiora la CE finale di ≈0,037 rispetto al lineare, con tutti i seed. È un risultato negativo solido *per questa scala*.
  - **`1-square`, seed 1337** (21:12; `local1h_h4_square`): CE finale **3,8699**, cioè **−0,0242 rispetto al lineare** (3,8941) e −0,0616 rispetto a 1−√ (3,9315).
    - Andamento: è dietro al lineare fino all'update 725 (al massimo +0,009 a 675). Lo supera a 750 e guadagna soprattutto alla fine (−0,022 a 825), quando il LR scende di colpo.
  - **Conclusione (b):** la previsione del meccanismo è **confermata** (con un solo seed). L'ordine è monotono rispetto a quanto a lungo il LR resta alto: `1-sqrt` (3,9315) > `linear` (3,8941) > `1-square` (3,8699). In questo regime poco allenato conta esplorare con LR alto, come dice la spiegazione bias-varianza di Dremov et al. Non è "qualsiasi forma diversa dal lineare peggiora".
  - **Cosa cambia per la Traccia C** (ipotesi):
    - L'obiettivo non è la CE finale, ma attraversare 3,0081611946 il prima possibile. Una forma con CE finale più bassa lascia margine, e il margine si può spendere accorciando il training, cioè meno token e meno tempo.
    - `1-square` però guadagna solo alla fine del cooldown. L'attraversamento potrebbe quindi spostarsi poco, a meno di accorciare tutto lo schedule.
    - E sulla 3090 il regime è diverso (≈14 token/parametro invece di ≈0,7): non sappiamo se l'ordine resta lo stesso.
  - **`linear-0.7`, seed 1337** (21:36; `local1h_lin07`): CE finale **3,9258**, cioè **+0,0317 rispetto al lineare**. Il LR all'update 600 è 4,02e-4, cioè 0,7 volte quello del lineare (5,74e-4): la forma è applicata correttamente. All'inizio è la migliore (4,1278 all'update 600), poi resta indietro dal 700. **Previsione confermata.**

  **Tabella finale delle forme (seed 1337, CE di validazione):**

  | Update | linear | 1-sqrt | 1-square | linear-0.7 |
  |---|---:|---:|---:|---:|
  | 600 | 4,1356 | 4,1314 | 4,1364 | 4,1278 |
  | 700 | 3,9938 | 3,9980 | 4,0013 | 4,0019 |
  | 750 | 3,9409 | 3,9602 | 3,9396 | 3,9609 |
  | 800 | 3,9071 | 3,9384 | 3,8924 | 3,9349 |
  | **840** | **3,8941** | **3,9315** | **3,8699** | **3,9258** |

## 2026-11-27 — Decisione su H4

- **H4 non va scartata, ma va riformulata.**
  - In locale lo svantaggio di 1−√ è solido (3 seed).
  - La causa più probabile è il regime: modello molto poco allenato, dove abbassare presto il LR toglie esplorazione. Lo indicano due previsioni azzeccate: `1-square` meglio, `linear-0.7` peggio.
  - Sulla 3090 il regime è quello dei paper (≈14 token/parametro), dove 1−√ e il lineare abbassato vincono. Lì il risultato può essere diverso.
- **Nuova formulazione:** "la *forma* del cooldown cambia il punto in cui si attraversa il target". Si provano tre rami dal vero `stage1_end.pt` della reference sulla 3090: `linear` (controllo), `1-sqrt` e `1-square`. Costano ≈3,5 GPU-h ciascuno.
  - Se vince `1-square`, la previsione è che guadagni solo alla fine del cooldown. Per anticipare l'attraversamento servirebbe allora accorciare tutto lo schedule: è una run diversa, da proporre a parte.
- **Cosa resta aperto:**
  - `1-square` e `linear-0.7` sono stati provati con un solo seed.
  - Non abbiamo misurato il β2 di AdamW nel cooldown (rimedio 2 della letteratura).
  - Nessuna di queste run misura il tempo al target della Traccia C.
- **Aggiornati:** il ledger e la sezione H4 di `PROPOSAL.md` / `PROPOSAL_IT.md`; log copiati in `runs/local1h_*`.

## 2026-11-28 — Cosa si può verificare in locale, e cosa ci hanno insegnato le run

**Ipotesi già in proposta: quanto sono verificabili sulla 3070 Ti**

| Ipotesi | In locale? | Perché |
|---|---|---|
| **H6** backend di loss (liger / torch / chunked) | **Sì, la più adatta** | È un microbenchmark di kernel, non di convergenza. 3070 Ti e 3090 sono entrambe Ampere con compute capability 8.6 (il log mostra 8.6 per la 3070 Ti), quindi l'ordine tra i backend dovrebbe trasferirsi. I valori assoluti vanno riconfermati sulla 3090, e le forme da 20 × 2048 righe vanno provate se stanno negli 8 GB. |
| **H3** checkpoint asincroni | In parte: si può già stimare | In locale un salvataggio da 1,4 GB costa 1,4–1,8 s (M7). Con circa 20 salvataggi in una run da ≈11 h sono ≈30–40 s, cioè ≈0,1%. È una stima: il disco della 3090 noleggiata può essere diverso. Probabile scarto. |
| H2 modalità di compilazione | In parte | Si misura il tempo di compilazione, ma l'autotuning sceglie kernel diversi su GPU diverse. |
| H1 graph break / CUDA graphs | Solo la correttezza | In locale il micro-batch è 2 invece di 20: l'overhead della CPU pesa molto di più, quindi in locale si sovrastimerebbe il guadagno. |
| H4, value embeddings, altre idee di convergenza | **No, direttamente** | Le run locali hanno ≈0,7 token/parametro contro ≈14 sulla 3090: l'esito dipende dal regime (vedi 2026-11-27). |

**Dati nuovi emersi dalle run** (dai log di `local1h_baseline`):
1. **Il regime (token per parametro) decide i confronti di convergenza.** È il limite principale del lavoro in locale. Per aggirarlo si può usare un *modello proxy* più piccolo allenato allo stesso rapporto token/parametro della 3090: in ~1 h a ~35k tok/s si vedono ~126M token, sufficienti per ~9M parametri a 14 token/parametro. Sarebbe un modello diverso da MiniPLE, quindi serve letteratura che dica se le classifiche si trasferiscono.
2. **Il cooldown con softmax completo è ≈18% più lento:** ≈31–32k tok/s contro ≈37–39k nella fase con softmax campionato (P = 10.240), sulle finestre senza validazione. La testa della loss pesa davvero, e questo rafforza H6.
3. **Il protocollo a rami è affidabile:** il rumore del resume è ≤ 0,0001. Da un solo `stage1_end.pt` sulla 3090 si possono provare molte varianti di cooldown a ≈3,5 GPU-h ciascuna.
4. **Rischio sul margine del target:** tra seed la CE finale varia di ≈0,006, mentre il margine della reference sul target è ≈0,00003 (3,00816 contro 3,0081612). Con lo stesso seed il rumore è ≤ 0,0001, ma è misurato su ~250 update, non su 18k. La reference sulla 3090 potrebbe quindi non attraversare il target. Lo sapevamo già, ma ora abbiamo un ordine di grandezza.

**Letture suggerite per colmare le lacune:**
- Bergsma et al. 2025, "Straight to Zero" (arXiv:2502.15938): il vantaggio delle diverse discese del LR dipende dai token per parametro. È proprio la nostra lacuna.
- Wortsman et al. 2023, "Small-scale proxies for large-scale Transformer training instabilities" (arXiv:2309.14322): quando un modello piccolo predice il comportamento di uno grande.
- Hägele et al. 2024 (arXiv:2405.18392), sezioni sulle leggi di scala: se il vantaggio delle forme si mantiene al variare della dimensione.
- Per la riproducibilità rispetto al margine del target: letteratura sulla varianza tra run e sul nondeterminismo della GPU (da cercare).

*Da verificare prima di citarli nella proposta:* Wortsman et al. e Bergsma et al. sono stati trovati o ricordati, ma non letti per intero in questa sessione.

## 2026-11-27 — Letteratura: perché 1−√ può perdere, e possibili rimedi

- **Fonte principale:** Dremov, Hägele, Kosson & Jaggi, "Training Dynamics of the Cooldown Stage in Warmup-Stable-Decay Learning Rate Scheduler", arXiv:2508.01483 v1 (TMLR 08/2025). Letto il PDF.
  - *Setup:* 210M parametri, AdamW, SlimPajama. Fase costante di 2,7B token, cooldown del 20%, sempre fino a LR 0.
  - *Spiegazione (Sez. 4.1, Fig. 6):* la forma del cooldown regola un compromesso **bias-varianza**. Le forme che tengono il LR alto più a lungo *esplorano* di più (bias basso, varianza alta); quelle che lo abbassano presto *sfruttano* la soluzione attuale (varianza bassa, bias alto). Vince la forma che minimizza bias + varianza. Nel loro setup sono `sqrt` e il "lowered linear 0.7" (lineare che parte dal 70% del LR di picco); il secondo è un po' migliore.
  - *Frase chiave:* «there is nothing special about the shape of sqrt».
  - *AdamW (Sez. 6.2, Fig. 11):* cambiare β1/β2 durante il cooldown sposta il risultato quanto cambiare forma; valori di β2 più alti vanno meglio.
- **Lettura del nostro risultato** (ipotesi, non verificata):
  - Nella run locale il modello è **molto** poco allenato: lo stage 1 vede 96M token per 146M parametri, cioè ≈0,7 token/parametro. In un regime così il termine di *bias* (quanto si è lontani dalla soluzione) domina, e conviene esplorare con LR alto. Una forma che abbassa il LR presto (1−√) perde. Questo combacia con quello che abbiamo visto: 1−√ è meglio solo nei primi 50 update del cooldown, poi peggio.
  - Sulla 3090 lo stage 1 è di 2,1B token, ≈14 token/parametro: vicino al loro setup (2,7B per 210M ≈ 13 token/parametro). Lì il risultato può essere diverso.
  - **Quindi il test locale non può decidere H4 per la 3090.**
- **Previsione verificabile subito:** se la spiegazione è giusta, il ramo `1-square` (LR alto più a lungo) deve fare **meglio** del lineare in locale. È già in coda nella sequenza delle run.
- **Possibili rimedi o varianti di H4** (non implementati):
  1. "lowered linear 0.7": lineare da 0,7 × LR di picco a 0. Serve un nuovo parametro di forma in `train.py`.
  2. β2 di AdamW più alto nel cooldown. Da noi AdamW aggiorna solo embedding e parametri non matriciali (58,8M parametri); le matrici usano Muon, e il paper non parla di Muon.
  3. Provare le forme dove contano davvero: rami dal vero `stage1_end.pt` della reference sulla 3090.
- **Implementato il rimedio 1** (17:55): nuova forma `--decay-shape linear-0.7` in `train.py`. È una scelta in più, quindi il default `linear` resta invariato. Test aggiornati (`tests/test_track_c_instrumentation.py`: valori della forma, confini, e scelte della CLI allineate a `DECAY_SHAPES`); tutti passano, e anche `check_starter.py`.
- **In coda dopo la sequenza dei seed** (`~/followup.sh`): ramo `linear-0.7` dal `stage1_end.pt` del seed 1337. La copia WSL di `train.py` viene aggiornata solo dopo la fine delle run in corso, così le run dei seed usano il codice di prima.
- **Previsione:** secondo la spiegazione bias-varianza, nel nostro regime poco allenato `linear-0.7` dovrebbe andare **peggio** del lineare, perché toglie subito il 30% del LR. Se invece va meglio, la spiegazione "serve esplorare" è sbagliata.
- **Altra fonte vista, ma non usata per decidere:** arXiv:2607.12360 (v1, luglio 2026). È teoria su modelli giocattolo (quadratiche, un MLP da ~9,6k parametri). Dice che se il cooldown aiuta dipende dal rumore del gradiente e dal fatto che l'ottimizzatore normalizzi l'update. Non confronta le forme e non parla di Muon (letto solo in parte).

## 2026-11-28 — H4 scartata, H6 avviata

- **Decisione del team:** **H4 scartata** dal piano per la 3090. Motivo: non si può verificare con l'hardware locale nel regime giusto, e in locale ha perso (+0,037 su 3 seed). Nella proposta è segnata come "DROPPED / SCARTATA"; evidenza e ledger restano. Il flag `--decay-shape` resta, con default `linear`, così le run registrate sono riproducibili.
- **Link chiesto:** Wortsman et al. 2023, https://arxiv.org/abs/2309.14322 (ICLR 2024).

### H6 — microbenchmark dei backend di loss (`scripts/bench_loss.py`, nuovo)

- **Ipotesi:** un backend di loss già presente nel codice è più veloce di Liger con le nostre forme. In particolare nel cooldown con vocabolario completo, che in locale è ≈18% più lento della fase campionata.
- **Metodo:** forward + backward con i percorsi del modello (`LigerFusedLinearCrossEntropyLoss`; `MiniPLE._chunked_linear_cross_entropy`, sia eager sia sotto `torch.compile` in modalità `max-autotune-no-cudagraphs`), autocast bf16, embedding FP32 con gather + cast come in `MiniPLE.forward`. 5 iterazioni di riscaldamento, 20 ripetizioni, mediana con eventi CUDA.
- **Il backend `torch` non è disponibile:** in torch 2.8 `F.linear_cross_entropy` / `nn.LinearCrossEntropyOptions` non esistono (verificato).
- **Problema trovato e corretto:** nella prima griglia le configurazioni compilate più tardive superavano il limite di 8 ricompilazioni di Dynamo e tornavano in silenzio a eager. Quei numeri non sono validi. Lo script ora azzera Dynamo a ogni configurazione; le forme della 3090 sono state rifatte (`runs/bench_loss/grid_compiled_fix.jsonl`).
- **Risultati, forme della 3090** (40.960 righe = 20 × 2048; mediana in ms; 3070 Ti):

  | Vocabolario | liger | chunked-8192 eager | compilato chunked-2048 | compilato chunked-8192 |
  |---|---:|---:|---:|---:|
  | P = 10.240 | **47,3** | 94,3 | 68,9 | 63,9 |
  | P = 14.336 | **59,5** | 143,9 | 89,3 | 85,2 |
  | 32.768 (completo) | **159,4** | 344,8 | 216,0 | 221,2 |

  Liger è il più veloce del 26–43%. Loss uguali entro 1e-6, gradienti entro ~5e-8.
- **Risultati, forme locali** (4.096 righe = 2 × 2048): qui vince il compilato chunked-8192: 6,4 contro 8,4 ms (P = 10.240), 9,7 contro 9,2 ms (P = 14.336, cioè pari), 19,7 contro 32,2 ms (completo).
- **Conclusione:** la classifica **dipende dal numero di righe**. Alle forme della 3090 **Liger, il default attuale, è già il migliore**: H6 è **negativa** e non c'è niente da cambiare per la run grande. Limite: sulla 3070 Ti Inductor avverte "Not enough SMs to use max_autotune_gemm mode", quindi sulla 3090 (più multiprocessori) le versioni compilate potrebbero andare un po' meglio. Il margine di Liger (≥26%) rende improbabile un sorpasso, ma va confermato con un breve benchmark sulla 3090.
- **In corso** (dalle 11:52; `~/h6runs.sh`): run end-to-end in locale, Liger contro chunked-8192 compilato nel modello, fase stabile (`pilot_local.sh`, 120 update) e cooldown (rami da 60 update dal `stage1_end.pt` locale). Servono a verificare se il microbenchmark predice la velocità reale del training. Previsione: in locale chunked più veloce, soprattutto nel cooldown, e il graph break di Liger sparisce. È un guadagno **solo locale**, che non si trasferisce alla 3090.

### H6 — run end-to-end in locale (12:30)

- **Risultati** (`runs/local_h6_*`, `runs/h6_cd_*`; stesso seed, stessi dati; il primo intervallo di log è escluso perché contiene il riscaldamento):

  | Fase | Liger | chunked-8192 compilato | Differenza |
  |---|---:|---:|---:|
  | stabile, campionato P = 10.240 (120 update, con timer di fase) | 38.123 tok/s | 38.327 tok/s | +0,5% (dentro il rumore, ≈1%) |
  | cooldown, vocabolario completo (60 update) | 28.953 tok/s | 33.174 tok/s | **+14,6%** |

  - Loss equivalenti: train loss entro 2e-4 (stabile) e 9e-5 (cooldown); CE di validazione all'update 100: 6,4086 contro 6,4088.
  - Graph break: Liger 32 righe di log, chunked **0**: con chunked la loss entra nel grafo compilato. Picco di memoria 3,9 contro 4,1 GiB.
- **Cosa ne ricaviamo:**
  1. Il microbenchmark **predice la direzione** del risultato reale.
  2. Il guadagno nel cooldown (+14,6%) è **più grande** di quanto previsto dal solo tempo della loss (≈0,5 s su ≈5,3 s per update, cioè ≈9%). Ipotesi, non verificata: il resto viene dal togliere il graph break di Liger, che permette a Inductor di fondere le operazioni attorno alla loss. Sarebbe un piccolo ritorno di H1, ma solo con micro-batch piccoli.
  3. Alla forma della 3090 (micro-batch 20) il microbenchmark dà invece Liger più veloce del 26–43%. Ci aspettiamo quindi che chunked sia **più lento** sulla 3090.
- **Decisione:**
  - Per la run grande si tiene `liger` (H6 negativa).
  - Sulla 3090 si fa una verifica di 5 minuti con `scripts/bench_loss.py --rows 40960`, più, volendo, due rami di cooldown da ~10 min (liger contro chunked), perché il punto 2 mostra che il risultato end-to-end può superare il microbenchmark.
  - Per le **mini run del team sulla 3070 Ti** si può usare `--loss-backend chunked --ce-chunk-size 8192`: il cooldown va ≈15% più veloce. Va usato **in entrambi i bracci** del confronto (baseline e idea), perché cambia leggermente i calcoli.

## 2026-11-28 — Verso la 3090: preparazione dati e scelta del fornitore

- **Corpus completo da 3B token** in preparazione in locale (WSL, `data/ultrafineweb_3b`), partita alle 13:17 con gli stessi argomenti di `scripts/train.sh`. Il download (diversi GB da Hugging Face) è stato approvato. Velocità osservata ≈1,1–1,25 M token/s; fine stimata verso le 14:30.
- **Modal scartato:** non offre la RTX 3090 (documentazione ufficiale: T4, L4, A10, L40S, A100, RTX PRO 6000, H100, H200, B200, B300). Il protocollo chiede "one RTX 3090, 24 GB".
- **Scelto Vast.ai.** Scritti:
  - `proposal/VASTAI_3090.md`: come scegliere l'istanza (RTX 3090 non Ti, on-demand, disco ≥ 80 GB, CUDA ≥ 12.8), installare, copiare i dati, lanciare, e la differenza tra stop e destroy;
  - `scripts/session1_3090.sh`: sessione 1 di diagnosi. Registra l'hardware, si blocca se la GPU non è una 3090 o se ci sono altri processi, poi controlla artifact, test e dati (con SHA256), esegue il microbenchmark H6 alla forma 3090 e il pilot `profile.sh` da 300 update, e impacchetta i log.
- **Da fare prima della sessione:** chiedere al docente se il corso assegna una 3090; commit + push per avere il codice sull'istanza (oppure rsync).
- **Guida rapida di Vast.ai ricevuta** (`vast_quickstart_updated.pdf`): `VASTAI_3090.md` è stato riallineato. Contiene ora la chiave SSH Ed25519 da registrare in Vast → Keys, i percorsi in `/workspace`, VS Code Remote-SSH, `~/.no_auto_tmux`, tmux, e cosa fanno stop e destroy. Differenza voluta rispetto alla guida generica: **niente** `python3 -m venv` + `pip install -r requirements.txt`. Si usa Python 3.12 via `uv` + `scripts/install.sh`, perché Ubuntu 22.04 ha Python 3.10 e il progetto fissa le versioni di PyTorch, FlashAttention e Liger.
- **Corpus 3B pronto** (14:17): preparazione **59 min** (13:17 → 14:17), uscita 0, `train.py --validate-data-only` OK ("Prepared data and frozen validation/tokenizer verified").
  - Dimensioni: 6.019.871.907 byte. File: `stage1_l2.bin` 3,0 GB, `decay_l2.bin` 1,8 GB, `decay_l3_qa.bin` 0,6 GB, `decay_l3_style.bin` 0,6 GB, `val_l2.bin` 10 MB.
  - Lo SHA256 di `val_l2.bin` coincide con la reference congelata (`cd9b0e5c…a81a8`).
  - Gli SHA256 di tutti i file sono in `proposal/DATA_ultrafineweb_3b.sha256`. Sull'istanza si controlla con `sha256sum -c`, così reference e candidato useranno gli stessi byte.
- **Chiave SSH** (14:48): creata la chiave Ed25519 sul PC di sviluppo (`%USERPROFILE%\.ssh\id_ed25519`, con passphrase) e registrata la parte pubblica in Vast.ai → Keys. Il primo tentativo era fallito: al posto del percorso del file era stato incollato il comando `Get-Content`, quindi nessuna chiave era stata creata.
- **Istanza Vast.ai noleggiata** (≈15:00): offerta scelta perché era l'unica con una sola GPU che rispettava tutti i requisiti. Scartate: Max CUDA 12.4 (×2), 2× 3090, PCIe 3.0 x4, 16 GB di RAM.
  - Istanza 63029115, macchina 67866, host 108684, California.
  - 1× RTX 3090 24 GB, Max CUDA 13.0.
  - AMD EPYC 7532 (16/64 CPU), 32 GB di RAM, PCIe 4.0 x16, NVMe con 82 GB di container disk.
  - Affidabilità 99,60%, verificata. Prezzo dell'offerta 0,223 $/h più la banda.
  - Template NVIDIA CUDA (`vastai/base-image`).

## 2026-11-28 — Correzione: H4 non è scartata

- **Correzione:** stamattina avevo segnato H4 come "scartata dal team", ma era un malinteso. La posizione del team è che H4 fosse solo **non verificabile sulla 3070 Ti**, per il regime di ≈0,7 token/parametro contro ≈14 sulla 3090. Le due proposte sono state ripristinate: H4 è "mantenuta, da provare sulla 3090" e le righe del ledger sono di nuovo "previste".
- **Il codice di H4 non era mai stato tolto** (`--decay-shape` con `linear`, `1-sqrt`, `1-square`, `linear-0.7`; test invariati).
- **Nuovi script per la 3090:**
  - `scripts/h4_3090.sh`: reference invariata (≈11 h, con `target.pt`, `stage1_end.pt`, log della GPU al secondo, stato di frequenze e potenza), poi rami di solo cooldown dal suo `stage1_end.pt` con `1-sqrt` e `1-square` (opzionale `linear-0.7`), poi riassunto e pacchetto dei log. Salta le parti già finite e non riprende in automatico una reference interrotta.
  - `scripts/summarize_h4.py`: primo attraversamento programmato, CE finale, curva del cooldown, tok/s per fase. Provato sui log locali `local1h_*`, riproduce i valori del 27/11.
- **Ipotesi da verificare sulla 3090:** nel regime vicino a quello dei paper (≈14 token/parametro), 1−√ attraversa il target a una validazione programmata **precedente** rispetto al lineare. `1-square` fa da ablazione del meccanismo: in locale era la forma migliore. La regola di decisione è quella già scritta nella proposta.
- **Costo previsto:** sessione 1 (≈0,75 h) + reference e 2 rami (≈18 h) ≈ 19 h × 0,223 $/h ≈ 4,2 $, più banda e disco.
- **Setup sull'istanza 3090** (15:10–16:05 circa):
  - `nvidia-smi`: **NVIDIA GeForce RTX 3090**, 24.576 MiB, driver 580.142, CUDA 13.0, nessun processo, **limite di potenza 390 W** (le 3090 di serie hanno di solito 350 W; da riportare tra le condizioni hardware).
  - Immagine effettiva: `vastai/pytorch_cuda-13.0.3`, in modalità Jupyter con tmux automatico. Il PyTorch dell'immagine non è usato.
  - Ambiente: Python 3.12.16 standalone di `uv`. `scripts/install.sh` con `pip` scaricava dal server di PyTorch a 0,4–0,8 MB/s e una connessione è caduta. Installati **gli stessi pacchetti e le stesse versioni** con `uv pip` (download in parallelo); il download è durato 72 min.
  - Verifica finale: `2.8.0+cu128 2.8.3.post1 NVIDIA GeForce RTX 3090`, come in WSL. Differenza da riportare: ambiente creato con `uv venv --seed` + `uv pip`, non con `pip`; versioni identiche.
  - La rete di questa macchina in download è lenta per connessione, nonostante gli ≈800 Mbit/s dichiarati. Prima di scegliere come avere i dati misuriamo la velocità della preparazione.
- **H6 sulla RTX 3090** (16:32, `runs/bench_loss_3090.jsonl` sull'istanza):
  - Inductor **fa l'autotuning GEMM** completo (sulla 3070 Ti no). I messaggi "out of resource … Hardware limit:101376" sono varianti scartate dall'autotuning, non errori.

  | Vocabolario (40.960 righe) | liger | chunked-2048 compilato | chunked-8192 compilato |
  |---|---:|---:|---:|
  | P = 10.240 | **26,66 ms** | 37,21 | 36,38 |
  | P = 14.336 | **35,57 ms** | 51,72 | 51,28 |
  | 32.768 | **90,52 ms** | 121,39 | 122,45 |

  - **Liger è più veloce da 1,34× a 1,44×**: lo stesso ordine trovato in locale. L'autotuning della 3090 non cambia la classifica.
  - Loss uguali entro 1e-6.
  - **H6 è chiusa, negativa: per la run grande si tiene `liger`.**
  - Rispetto alla 3070 Ti, Liger è 1,7–1,8× più veloce sulla 3090.

## 2026-11-28 — H6 chiusa; H2 testata sulla 3090 mentre i dati salgono

- **H6 chiusa (negativa)**, sulla 3070 Ti e poi sulla 3090. Liger, il default, è il backend di loss più veloce; sulla 3090 lo è da 1,34× a 1,44× anche con l'autotuning GEMM completo. Nessuna modifica per la run grande. Nel report va come risultato negativo documentato: ipotesi, microbenchmark su due GPU, prova end-to-end in locale, conclusione.
- **Caricamento dei dati** dalla WSL con `rsync -avzP` a ≈3,3 MB/s (molto meglio della stima di ≈0,8 MB/s fatta su `scp`). Sull'istanza non si potevano rigenerare: Hugging Face chiudeva le connessioni e dopo 5 min erano stati scritti 0 token.
- **Per non lasciare la GPU ferma: test H2 senza dati.** Nuovi `scripts/bench_compile.py` e `scripts/h2_3090.sh`.
  - Il test usa il modello vero (flash, Liger, bf16) su token sintetici con la forma della ricetta (20 × 2048), forward + backward, senza ottimizzatore (Muon ≈1%).
  - Per ogni modalità di compilazione (eager, `default`, `max-autotune-no-cudagraphs` della ricetta, `max-autotune` con CUDA graphs) si usa un processo nuovo con cache vuota, e si misura:
    - il tempo fino al primo step (compilazione e autotuning);
    - lo step mediano a regime;
    - i tok/s;
    - la memoria;
    - sia nella fase campionata (P = 10.240) sia con il vocabolario completo (ricompilazione).
  - **Ipotesi H2:** se il tempo in più di compilazione di `max-autotune` è maggiore di quanto fa risparmiare in ≈11 h, `default` arriva prima. `max-autotune` con CUDA graphs dà anche un primo segnale su H1.
  - Provato in locale (3070 Ti, micro-batch 2): funziona. eager 211,8 ms per step contro `default` 110,5 ms; compilazione ≈48 s per fase. Il passaggio al vocabolario completo ricompila (≈45 s).
- **Risultati H2 sulla 3090** (16:40–16:51, `runs/h2_3090/` sull'istanza; forward + backward a micro-batch 20 × 2048, token sintetici, cache vuota):

  | Modalità | Fase campionata: 1° step / mediana | Vocabolario completo: 1° step / mediana | Picco |
  |---|---|---|---:|
  | eager | **OOM** (23,5 GiB) | — | — |
  | `default` | 54,5 s / 469,6 ms (87.220 tok/s) | 51,4 s / 533,5 ms (76.772 tok/s) | 17,9 GiB |
  | `max-autotune-no-cudagraphs` (ricetta) | 258,2 s / 445,8 ms (91.885 tok/s) | 176,0 s / 509,6 ms (80.376 tok/s) | 18,7 GiB |
  | `max-autotune` (CUDA graphs) | in corso | | |

  - **Conto per una run intera** (stima mia dai numeri sopra; non include ottimizzatore, dati e la ricompilazione per P = 14.336):
    - `max-autotune` fa risparmiare ≈23,8 ms per microbatch nella fase campionata (−5,1%) e ≈23,9 ms nel cooldown (−4,5%). Sui 73.240 microbatch della ricetta sono ≈1.745 s ≈ 29 min.
    - In cambio costa ≈328 s ≈ 5,5 min in più di compilazione.
    - Saldo: **≈ +24 min a favore della ricetta attuale** su ≈11 h.
  - **H2 negativa:** `max-autotune-no-cudagraphs` è la scelta giusta; passare a `default` farebbe arrivare più tardi.
  - **Eager non ci sta in memoria** a micro-batch 20: la compilazione serve anche per la memoria, non solo per la velocità.
  - Coerenza: ≈92k tok/s in forward + backward contro ≈84,6k tok/s end-to-end storici. La differenza è plausibile (ottimizzatore, dati, validazioni).
  - **Da fare ancora:** verifica SHA256 dei dati caricati, poi la sessione 1.
- **`max-autotune` con CUDA graphs (H1), stesso test:**
  - Fase campionata: 1° step 238,4 s, mediana **433,7 ms** (94.442 tok/s).
  - Vocabolario completo: 1° step 143,8 s, mediana **497,0 ms** (82.422 tok/s).
  - Picco di memoria uguale alla ricetta.
  - Rispetto alla ricetta: step **−2,7%** (campionato) e **−2,5%** (completo); compilazione ≈52 s *più breve*.
  - Stima per una run intera: ≈15–16 min in meno su ≈11 h (≈2,4%).
  - **È il primo segnale positivo**, ma riguarda solo forward + backward: mancano ottimizzatore, dati e accumulo dei gradienti.
  - **Prossimo test** (`scripts/h1_cudagraphs_3090.sh`): A/B end-to-end nel training vero, ricetta (A) contro `--compile-mode max-autotune` (B). Ordine A B B A per compensare le derive di temperatura e frequenza; 300 update per braccio, senza timer di fase né profiler (aggiungono sincronizzazioni che nasconderebbero il guadagno); confronto di tok/s e train loss step per step. Durata ≈1 h. Il flag `--compile-mode max-autotune` esiste già in `train.py`, quindi non serve codice nuovo.
- **Stop automatico per le run notturne:** aggiunto `AUTO_STOP=1` a `scripts/h4_3090.sh`. Usa la chiave API per istanza di Vast.ai (`CONTAINER_API_KEY`, vale solo per questa istanza) e la CLI `vastai`.
  - All'avvio verifica variabili e CLI con una chiamata innocua `start instance`, e si blocca subito se qualcosa non va.
  - All'uscita, con successo o con errore, fa **stop** dell'istanza (mai destroy) dopo 60 s.
  - Un `Ctrl+C` manuale disattiva lo stop.
  - Provato in locale con `vastai` e `nvidia-smi` finti: senza variabili si blocca all'avvio; con un training fallito chiama prima `start` e poi `stop`; senza `AUTO_STOP` non chiama mai `vastai`.
- **Sessione 1 sulla 3090** (17:01–17:18): tutti i passi OK, pilot da 300 update `complete`, log in `runs/session1_results.tar.gz` (36 KB). **Da analizzare**: va scaricato sul PC.
- **A/B CUDA graphs, primo tentativo** (17:18–17:55):
  - Braccio A (ricetta): 300 update, primo update a 277,8 s, mediana **85.726 tok/s**, picco 19,16 GiB.
  - Braccio B (`--compile-mode max-autotune`): **fallito due volte** con `RuntimeError: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run` (`model.py:497`, forward).
  - Causa: con 4 microbatch per update, una replica dei CUDA graphs sovrascrive uscite ancora usate. Il messaggio di PyTorch stesso suggerisce `torch.compiler.cudagraph_mark_step_begin()` prima di ogni chiamata al modello.
  - Lo script di riepilogo andava in errore sui bracci falliti: corretto (ora li segnala come FAILED).
- **Correzione in `train.py`:** `cudagraph_mark_step_begin()` all'inizio di ogni microbatch, **solo** se la modalità di compilazione cattura CUDA graphs (`uses_cudagraphs`, oggi solo `max-autotune`). Con la ricetta il ciclo di training è invariato. Aggiunto un test che lo verifica; 13/13 test OK, `check_starter` OK. Prova in locale (3070 Ti, 30 update, B poi A) in corso.

## 2026-11-28 — Analisi della sessione 1 sulla 3090 (log scaricati in `Downloads/session1_results.tar.gz` e `h1_cudagraphs_results.tar.gz`)

- **Dati:** gli SHA256 calcolati sull'istanza coincidono con quelli della WSL per tutti i file: stessi byte. Validazione dei dati OK, 41/41 test unitari OK, artifact OK.
- **GPU:** limite di potenza predefinito **390 W** (massimo regolabile 420 W), frequenza massima 2.115 MHz. Durante il training la GPU sta **a ridosso del limite di potenza**: ≈382–384 W di media nei momenti di lavoro, SM al 98–99%, ≈1.800 MHz, 70–78 °C.
- **Pilot di 300 update, ricetta invariata con timer di fase** (`profile.sh`):
  - **≈85,3k tok/s** a regime, contro gli ≈84,6k del log storico: la reference sulla nostra 3090 è coerente con quella storica.
  - **Avvio a freddo:** primo update a 306 s dal lancio (compilazione + autotuning), cioè ≈0,8% di ≈11 h.
  - **Fasi:** backward 60,1%, forward 34,4%, ottimizzatore 1,7%, grad clip 0,2%, dati 0,1%, candidati 0,1%. Un checkpoint costa 2,6 s, una validazione 2,4 s.
  - **Graph break:** solo quello voluto di Liger (`model.py:454`). **Ricompilazioni:** 7, tutte di `update_bucket` di Muon. Stesso quadro del pilot locale.
  - **Profiler** (update 101–103): le moltiplicazioni di matrici (cutlass, triton `mm`) dominano; FlashAttention ≈12% del tempo CUDA. La voce "Command Buffer Full" (≈9%) indica che la CPU riempie la coda dei kernel e aspetta la GPU: **la GPU è il collo di bottiglia, non la CPU**.
- **Cosa ne segue per le ipotesi:**
  - **H3 (checkpoint asincroni): negativa.** ≈20–23 salvataggi × 2,6 s ≈ 1 min su ≈11 h (≈0,15%).
  - **H1:** il meccanismo "graph break in ogni layer" è smentito anche sulla 3090. La GPU è già satura e limitata dalla potenza, quindi i CUDA graphs possono dare al massimo pochi punti percentuali (il microbenchmark diceva ≈2,6%). Da confermare con l'A/B corretto.
  - **D1:** ≈85k tok/s × ≈0,6 GFLOP/token (stima M6) ≈ 51 TFLOP/s ottenuti. Il picco BF16 della 3090 va ancora preso dalla scheda tecnica NVIDIA.
- **Scoperta importante: rumore tra run identiche ≈4%.** I due bracci A dell'A/B, cioè la stessa ricetta lanciata due volte sulla stessa macchina, hanno dato **85.726** e **89.207** tok/s (+4,1%), con loss uguali entro 7e-4 e frequenze quasi uguali (1.797 contro 1.810 MHz). Ipotesi, non verificata: `max-autotune` sceglie kernel diversi a ogni compilazione a freddo, e quindi la velocità cambia da run a run. **Conseguenza:**
  - un guadagno del 2–3% (CUDA graphs) **non si può misurare** con una sola coppia di run;
  - anche reference e candidato della Traccia C ne risentono: servono più ripetizioni o un controllo dell'autotuning.
  - Da indagare.
- **Test locale della correzione per i CUDA graphs: non basta.** Con `cudagraph_mark_step_begin()` a ogni microbatch, `--compile-mode max-autotune` fallisce ancora già nel primo update, durante il **backward**. Messaggio: "accessing tensor output of CUDAGraphs that has been overwritten … Gradient addition node due to multiple use of tensor", in `_decoder` sulla **embedding condivisa** (`token_embedding` è usata due volte: input e PLE, e il suo peso fa anche da testa della loss). La ricetta (braccio A) nello stesso test funziona.
  - **Decisione (mia proposta): CUDA graphs / H1 in pausa.** Il guadagno atteso (≤ ≈2,6% dal microbenchmark) è **più piccolo del rumore tra run identiche (≈4%)**, e farli funzionare richiede modifiche più profonde (per esempio clonare le uscite o compilare l'intero step con l'ottimizzatore), con il rischio di cambiare i calcoli.
  - La modifica a `train.py` resta: è inerte per la ricetta, ed è la versione caricata sull'istanza prima della reference. Il commento dice che non è sufficiente.

## 2026-11-28 — Lanciata la run lunga sulla 3090: reference + rami H4

- **19:01 ora italiana (18:01:50 UTC):** `AUTO_STOP=1 bash scripts/h4_3090.sh` sull'istanza 63029115.
  - Controlli prima del lancio: SHA256 dei dati 6/6 OK; `ID=63029115 KEY=presente`; 0 processi sulla GPU; CLI `vastai` installata. Lo script ha stampato "AUTO_STOP armed", quindi la chiamata di prova `start instance` è andata a buon fine.
  - Ordine: reference invariata (`runs/ref_3090`, cooldown lineare, target reale, `target.pt` al primo attraversamento, `stage1_end.pt` all'update 12.817), poi i rami `1-sqrt` e `1-square` dal suo `stage1_end.pt`. Infine `runs/h4_summary.md`, `runs/h4_results.tar.gz` e **stop automatico** dell'istanza.
  - Tempi previsti: reference ≈11 h (fine ≈06:00 del 29/11), rami ≈3,5 h ciascuno, stop ≈13:00–13:30 del 29/11. Costo ≈4 $.
- **Ipotesi in prova:**
  - (1) la reference sulla nostra 3090 attraversa il target, e se sì a quale validazione programmata (la storica solo all'ultima, 18.310);
  - (2) H4: un cooldown diverso (1−√ o 1−square) attraversa il target a una validazione programmata **precedente**.

- **Nota sugli orari:** gli orari delle voci sulla 3090 presi dai log dell'istanza (H6 16:32, H2 16:40–16:51, sessione 1 17:01–17:18, A/B 17:18–17:55) sono in **UTC**. In Italia è un'ora in più: il lancio della run lunga alle 18:01 UTC corrisponde alle 19:01 italiane.
- **Riassunto per il gruppo** pubblicato come pagina privata: `proposal/riassunto_28nov.html` → https://claude.ai/artifact/AHJpHtcYGE3v8YuLvQJBHd (si condivide dal menu Share).

## 2026-11-28/29 — Nuova idea: batch che cresce durante il training (pilot locale, 3070 Ti)

- **Fonte:** Merrill, Arora, Groeneveld, Hajishirzi, "Critical Batch Size Revisited" (arXiv:2505.23971; letta la versione HTML v3).
  - Il batch critico (oltre il quale un batch più grande costa token) parte da quasi zero e cresce durante il training.
  - Il loro *batch warmup*: batch che raddoppia a soglie fisse, con LR × √2 a ogni raddoppio (regola della radice quadrata per ottimizzatori tipo Adam).
  - Risultato su OLMo 1B: loss leggermente più bassa del batch piccolo fisso (dopo l'anneal 2,5433 contro 2,5486) con il 43% di step in meno. Un solo confronto, senza seed né barre d'errore.
  - Vedi anche Fazla et al., arXiv:2610.02355 (batch adattivo; letto solo in parte).
- **Ipotesi (H7, candidata):** con un batch più piccolo nei primi token (più update dell'ottimizzatore per token, mentre il batch critico è piccolo) si arriva alla stessa CE con meno token.
  - Per la Traccia C conta perché il micro-batch non cambia: si riduce solo l'accumulo dei gradienti. La velocità in token/s dovrebbe quindi restare quasi uguale, ma va misurata sulla 3090.
  - I token al primo attraversamento sono deterministici, quindi non soffrono del rumore di ≈4% dei token/s.
- **Codice (non committato):**
  - `train.py`: `--batch-ramp TOKENS:SPLIT,...` e `--batch-ramp-lr sqrt|constant`, entrambi spenti di default.
    - Fino a TOKENS token, ogni update programmato si divide in SPLIT update dell'ottimizzatore da grad-accum/SPLIT microbatch.
    - Confini in token, ordine dei dati, validazioni e checkpoint restano identici.
    - La rampa deve finire prima dell'inizio del mix di dati.
    - Un resume con una rampa diversa viene rifiutato.
  - `tests/test_track_c_instrumentation.py`: 5 test nuovi (15/15 OK in WSL).
  - `scripts/compare_ramp.py`: confronta le curve di validazione a parità di token con le baseline replicate sui seed.
- **Correttezza:** 3 update con il codice di prima e con quello nuovo, a flag spento, danno loss e norme dei gradienti **identiche** (9,3657 / 9,3586 / 9,3556; grad 1,28 / 1,30 / 1,32). Con la rampa il LR del primo update è 4,84e-6, cioè la metà di 9,68e-6, come vuole la regola √ con split 4.
- **Pilot** (`~/ramp.sh` in WSL, 22:48–01:14):
  - stessi dati, schedule (840 update), seed 1337 e impostazioni di `local1h_baseline`;
  - unica differenza: `--batch-ramp 10000000:4,30000000:2`, cioè 40.960 token per update dell'ottimizzatore fino all'update 62, 81.920 fino al 184, poi il batch pieno (163.840);
  - due bracci: regola `sqrt` e LR `constant`.
- **Risultati** (CE di validazione a parità di token; rumore tra i 3 seed della baseline ≈0,02 nei primi 8M token, ≈0,006 alla fine):

  | Token | Baseline 1337 | Rampa sqrt | Rampa LR costante |
  |---:|---:|---:|---:|
  | 8,2M | 7,2595 | 6,8224 (−0,437) | 6,5232 (−0,736) |
  | 28,7M (fine rampa) | 5,9067 | 5,5168 (−0,390) | 5,1108 (−0,796) |
  | 53,2M | 5,0484 | 4,8232 (−0,225) | 4,4841 (−0,564) |
  | 81,9M | 4,3852 | 4,2591 (−0,126) | 4,1137 (−0,272) |
  | 94,2M (inizio cooldown) | 4,2157 | 4,1267 (−0,089) | 4,0201 (−0,196) |
  | **137,6M (finale)** | **3,8941** | **3,8498 (−0,044)** | **3,7849 (−0,109)** |

  - Le CE finali delle baseline con seed 1337 / 42 / 2024 sono 3,8941 / 3,9002 / 3,8967, con una differenza massima di 0,0061. Il vantaggio finale è quindi **≈7×** quella differenza per sqrt e **≈18×** per il LR costante.
  - Il vantaggio si restringe dopo la rampa e soprattutto nel cooldown, ma non si chiude.
  - **Discesa sotto la CE finale della baseline (3,8941):**
    - LR costante: tra 106,5M e 110,6M token, cioè ≈20% di token in meno;
    - sqrt: a 122,9M token, ≈10% in meno.

    Sono punti a metà del cooldown: un'indicazione, non un attraversamento valido per il protocollo (serve una run con budget più corto).
  - **Stabilità:** nessun NaN; picco della norma dei gradienti 1,45 (sqrt) e 1,46 (costante), contro 1,29 della baseline.
  - **Tempo:** braccio costante 4.175 s di training, dentro l'intervallo dei 3 seed della baseline (4.092–4.205 s). Il braccio sqrt (4.527 s) era più lento anche nelle fasi dopo la rampa, dove il codice è identico: era rumore della macchina locale, non un costo della rampa. Durante la rampa la velocità cala comunque (≈32,9k contro 36,7–39,3k tok/s nel braccio sqrt), per gli update dell'ottimizzatore in più.
- **Interpretazione e limiti:**
  - È **un solo seed** per braccio: va replicato con i seed 42 e 2024 prima di metterlo in proposta.
  - **Il meccanismo è "più update all'inizio":** la rampa aggiunge ≈308 update dell'ottimizzatore (+37%). Il braccio a LR costante, che li fa a pieno LR, guadagna più del doppio dello sqrt. Il paper consiglia la regola √ come più sicura: qui il risultato va nella direzione opposta.
  - **Trasferibilità (il punto debole):** in locale la run ha solo 840 update (meno di 1 token/parametro) e la rampa copre il 22% del training. Sulla 3090 gli update sono ≈18.300 e una rampa da 30M token sarebbe l'1% della run. Il guadagno lì può essere molto più piccolo: solo una run sulla 3090 lo dirà.
  - **Costo atteso sulla 3090:** piccolo. Lo split 4 o 2 divide l'accumulo di 4 senza cambiare il micro-batch 20, e l'ottimizzatore pesa l'1,7% per update, solo durante la rampa.
- **Log copiati in** `runs/local1h_ramp_sqrt` e `runs/local1h_ramp_constant` (`metrics.jsonl`, `train.log`; launcher e tabella di confronto in `runs/local1h_ramp_sqrt/`). I checkpoint sono rimasti in WSL.
- **Prossimi passi:**
  1. Replica in locale del braccio a LR costante con i seed 42 e 2024 (≈2,5 h).
  2. Sulla 3090, quando si libera: run completa con la rampa contro la reference, al primo attraversamento programmato del target. Da decidere se scalare la rampa in token assoluti (30M) o in proporzione alla run.

## 2026-11-29 — Risultati della run lunga sulla 3090: reference + rami H4

- **Cosa:** `AUTO_STOP=1 bash scripts/h4_3090.sh` su Vast (RTX 3090, istanza 63029115). Reference 18:01→04:12 UTC, ramo 1-sqrt 04:12→07:35, ramo 1-square 07:35→10:59; poi stop automatico. Pacchetto scaricato il 30/11 (897 KB), log copiati in `runs/3090_h4/`.
- **Ipotesi:** con ≈14 token/parametro (come nei paper) il cooldown 1−√ fa scendere prima la CE e attraversa il target a una validazione programmata precedente; 1−square fa il contrario.
- **Risultati (CE di validazione):**

  | Update | Storico | Reference nostra | 1−√ | 1−square |
  |---:|---:|---:|---:|---:|
  | 13.000 | 3,1628 | 3,1618 | 3,1482 | 3,1645 |
  | 15.000 | 3,1068 | 3,1051 | 3,0718 | 3,1381 |
  | 17.000 | 3,0398 | 3,0404 | 3,0258 | 3,0673 |
  | 18.000 | 3,0125 | 3,0148 | 3,0117 | 3,0251 |
  | 18.250 | 3,0085 | 3,0105 | 3,0095 | 3,0165 |
  | **18.310 (finale)** | **3,0082** | **3,0103** | **3,0094** | **3,0161** |

  - **Nessuna run attraversa il target 3,00816**, nemmeno la reference abbinata (+0,0021). Per il protocollo è "non raggiunto": il quasi-attraversamento non si arrotonda.
  - La nostra reference segue la curva storica entro ±0,005 per tutta la run: la differenza finale viene dal corpus ricostruito (non identico byte per byte a quello storico) e dal rumore tra run.
  - **1−√** è molto avanti durante il cooldown (fino a −0,034), ma alla fine il vantaggio si riduce a −0,0008, probabilmente dentro il rumore.
  - **1−square** perde (+0,0059): l'ordine locale si ribalta, come previsto dalla spiegazione di Dremov et al. sul regime.
  - **Tempi:** reference 36.612,7 s di processo fino alla validazione finale (storico 39.633 s, ma con confini diversi); tok/s mediani: stable 87.276, mix 86.127, cooldown 76.805. Picco 19,24 GiB.
- **Interpretazione:** H4 da sola è **negativa per Track C**: cambia la forma della curva, non il punto d'arrivo. Il vero problema emerso è che **sul nostro corpus la ricetta non arriva al target**: qualunque candidato deve finire almeno ≈0,002 sotto la reference, e la forma del cooldown non basta.
- **Prossimi passi da decidere:** idee che abbassano la CE *finale* (non solo la velocità), ad esempio un cooldown più lungo, β2 di AdamW più alto nel cooldown (Dremov et al.) o la rampa del batch/LR provata in locale; misurare il rumore tra run sulla 3090 prima di credere a differenze di ≈0,001.

## 2026-11-30 — Nuova teoria: abbassare la CE finale (H7 batch che cresce + H8 cooldown più lungo)

- **Perché:** la reference sulla 3090 non raggiunge il target (3,0103 contro 3,00816). Più velocità non basta: serve una CE finale più bassa di almeno ≈0,002.
- **Paper letti:**
  - Merrill et al. (arXiv:2505.23971v3): il batch critico parte da quasi zero e cresce. Il batch che cresce dà −0,0053 dopo l'anneal su OLMo 1B (una run).
  - Fazla et al. (arXiv:2610.02355v1): il batch adattivo batte i batch fissi a parità di token su modelli da 100M a 1B a ≈20 token/parametro (3 seed; letto in parte da un riassunto).
  - Schaipp et al. (arXiv:2501.18965v2): un bound di ottimizzazione convessa che prevede la loss in funzione dello schedule di LR.
- **Test gratuito su CPU (nuovo `scripts/simulate_schedule.py`):**
  - adattato il modello di Schaipp **solo** sul cooldown della reference (RMSE 0,0015), poi previsti i due rami H4 che il modello non aveva mai visto;
  - **prevede bene:** 1−square finale +0,0061 previsto contro +0,0059 misurato; 1−√ −0,0020 contro −0,0008; a metà cooldown errori ≤0,003, con l'ordine giusto;
  - il modello tende a sopravvalutare i guadagni di ≈0,001–0,003.
- **Previsione chiave:** un cooldown lineare che parte all'update 9.155 (metà run, dove c'è già `mix_start.pt`) finisce ≈0,004 sotto la reference e attraversa il target all'update 18.000.
  - Con l'errore del modello il margine è sottile ma positivo.
  - Le previsioni con budget più corti non sono affidabili: non usarle.
- **Prossimo test proposto (H8):**
  - ramo da `mix_start.pt` sulla 3090, ≈5 h, ≈1,2 $;
  - serve aggiungere `--decay-start` a `train.py`;
  - regola di decisione scritta nelle proposte.
- **H7:**
  - replicare in locale la rampa a LR costante (seed 42 e 2024), poi una run completa sulla 3090;
  - è il motivo in più per **non** fare Destroy dell'istanza: lì ci sono `mix_start.pt` e `stage1_end.pt`.

## 2026-11-30 — H8 implementata: `--decay-start-tokens` e script per la 3090

- **Codice (non committato):**
  - `train.py`: nuova opzione `--decay-start-tokens TOKENS`. Default 0 = ricetta invariata.
    - Sposta solo l'inizio della discesa del LR; i confini del mix di dati e del softmax completo restano fermi.
    - Un inizio diverso è ammesso solo come ramo esattamente dal nuovo inizio (per esempio `mix_start.pt`) e solo prima di quello del checkpoint. Gli altri resume vengono rifiutati, come per `--decay-shape`.
  - 2 nuovi test unitari: 17/17 OK in WSL; `check_starter` PASS.
  - `scripts/h8_3090.sh`: ramo da `runs/ref_3090/mix_start.pt` con `--decay-start-tokens 1500000000` (update 9.155), con `AUTO_STOP=1`, riassunto e pacchetto dei log.
  - `scripts/summarize_h4.py`: mostra anche l'inizio anticipato del cooldown.
- **Prova sulla 3070 Ti:** ramo da `local1h_baseline/mix_start.pt` (update 420 su 840), 30 update.
  - Il LR scende da 421 esattamente come previsto: 5,871122e-4 a 430, 5,727924e-4 a 440, 5,584726e-4 a 450, identici al valore calcolato.
  - Stage `decay-l3_mix_75`: il mix di dati e il softmax P=10.240 sono invariati.
  - Validazione a 425: 4,6724 contro 4,6727 della baseline, quindi il resume è fedele.
  - Un resume da un punto sbagliato viene rifiutato con "Resume LR-decay-start mismatch".
- **Prossimo passo:** caricare i file sull'istanza e lanciare `AUTO_STOP=1 bash scripts/h8_3090.sh` (≈5 h, ≈1,2 $).

## 2026-11-30 — Risultato di H8 sulla 3090 (cooldown dall'update 9.155)

- **Cosa:** `AUTO_STOP=1 bash scripts/h8_3090.sh`, ramo da `runs/ref_3090/mix_start.pt` con `--decay-start-tokens 1500000000`. Partito alle 01:44 UTC, finito alle 07:10 UTC (≈5,4 h), poi stop automatico. Log in `runs/3090_h8/`.
- **Ipotesi:** facendo partire prima la discesa del LR, la CE finale scende di almeno 0,002 sotto la reference e attraversa il target. Il simulatore prevedeva −0,0040.
- **Risultati (CE di validazione):**

  | Update | Reference | H8 | Δ |
  |---:|---:|---:|---:|
  | 10.000 | 3,2541 | 3,2426 | −0,0115 |
  | 13.000 | 3,1618 | 3,1109 | −0,0509 |
  | 15.000 | 3,1051 | 3,0706 | −0,0345 |
  | 17.000 | 3,0404 | 3,0274 | −0,0130 |
  | 18.000 | 3,0148 | 3,0114 | −0,0034 |
  | **18.310 (finale)** | **3,0103** | **3,0086** | **−0,0017** |

  - **Non raggiunto per 0,0004** (target 3,00816). Il protocollo non permette di arrotondare.
  - Avanti rispetto alla reference in **tutte** le valutazioni. Token/s invariati (85.009 contro 86.127 nel tratto a mix 75%; 76.205 contro 76.805 nel cooldown).
- **Regola di decisione:** il risultato cade tra i due casi previsti (non è almeno 0,002 sotto, non è entro ±0,001), quindi è **non conclusiva, parzialmente positiva**. H8 da sola non basta: niente run di conferma.
- **Il simulatore:**
  - prevede bene la *forma* della curva (a 10.000: −0,0113 previsto contro −0,0115 misurato);
  - sopravvaluta i guadagni *finali* di un fattore ≈2–2,5 (H8 −0,0040 contro −0,0017; 1−√ −0,0020 contro −0,0008);
  - le perdite le prevede bene (1−square).
  - Una regola pratica: guadagno finale reale ≈ 0,4–0,5 × quello previsto.
- **Cosa ci insegna:**
  - finora è la prima modifica che abbassa davvero la CE finale sulla 3090 senza costi di velocità;
  - mancano 0,0004, molto meno di quanto serviva all'inizio (0,0021);
  - quindi H8 è un buon ingrediente da **combinare** con un'altra leva indipendente: H7 (batch che cresce, agisce all'inizio) oppure β2 più alto nel cooldown (Dremov et al.).
- **Attenzione:** il rumore tra seed sulla 3090 non è misurato. −0,0017 è 17 volte il rumore del resume (1e-4), ma potrebbe essere vicino al rumore tra seed (in locale era 0,006 a una scala diversa).

## 2026-11-30 — H8 + β2 più alto nel cooldown: implementazione e prova locale

- **Perché:** a H8 mancano 0,0004 al target. Serve una seconda leva indipendente, che non sposti il LR. Il team ha scelto β2 di AdamW più alto nel cooldown.
- **Fonte (letta nel sorgente TeX, perché il PDF non si apriva):** Dremov, Hägele, Kosson & Jaggi, arXiv:2508.01483v1 (TMLR 2025), Sez. 6.2, Fig. 11.
  - Base (0,9, 0,95), cooldown sqrt, 210M parametri.
  - Alzando solo β2 = 0,95^p, con p da 0,1 a 1e-5 (β2 da 0,995 a 0,999999), i valori più alti vanno meglio. La differenza è paragonabile a quella tra forme di cooldown (perplexity ≈18,2–18,8).
- **Scelta del valore: β2 = 0,999.** PyTorch corregge il bias di AdamW con il passo globale:
  - con 0,999 a ≈9.155 passi la correzione vale ≈1, quindi nessun effetto collaterale;
  - con i valori estremi del paper (0,999995) varrebbe ≈0,044, cioè passi di AdamW ≈4,7× più piccoli al momento del cambio: sarebbe un secondo cambiamento nascosto.
- **Codice (non committato):**
  - `train.py --cooldown-beta2` (default 0 = ricetta). Dall'inizio della discesa del LR solo il gruppo AdamW (58,8M parametri: embedding/testa condivisa, norme, sink) usa il nuovo β2; Muon invariato.
  - I checkpoint a metà cooldown salvano i β del cooldown e vengono ricaricati correttamente. Cambiare β2 dopo l'inizio del cooldown viene rifiutato.
  - 18/18 test OK e `check_starter` PASS. `scripts/h8_3090.sh` accetta `COOLDOWN_BETA2=...`; `summarize_h4.py` mostra β2 nell'etichetta.
- **Prova sulla 3070 Ti (30 update da `mix_start.pt` locale):**
  - LR e dati sono identici alla prova H8; la loss di training cambia (4,2200 contro 4,2241 a 430), quindi β2 agisce davvero.
  - Il checkpoint a 440 ha β (0,9, 0,999) e la ripresa da lì funziona.
  - La ripresa con β2 diverso viene rifiutata, ma dal controllo di `muon.py` ("Muon checkpoint mismatch for betas") prima che dal nuovo controllo. Va bene lo stesso: il messaggio è solo meno chiaro.
- **Regola di decisione scritta nelle proposte prima della run:**
  - CE finale ≤ target → run di conferma ininterrotta;
  - entro ±0,0005 da H8 semplice → nessun effetto;
  - peggiore di più di 0,0005 → negativa.
- **Prossimo passo:** caricare `train.py`, `scripts/h8_3090.sh`, `scripts/summarize_h4.py` e il file dei test sull'istanza, poi `COOLDOWN_BETA2=0.999 AUTO_STOP=1 bash scripts/h8_3090.sh` (≈5,4 h, ≈1,2 $).
- **Download automatico (aggiunto dopo):** nuovo `scripts/fetch_results.ps1`, da lanciare sul PC. Ogni 5 minuti controlla via ssh se la run ha scritto `DONE` e il pacchetto; quando è pronto lo scarica in Downloads e suona. Non ferma né distrugge niente. Requisiti:
  - la chiave caricata nell'ssh-agent di Windows (`ssh-add`), perché uno script non può digitare la passphrase;
  - la run lanciata con `AUTO_STOP_DELAY=1800`, così l'istanza resta accesa 30 minuti dopo la fine (≈0,11 $).
- **Lanciata (30/11):** partita alle 16:37:52 UTC (17:37 ora italiana) con `COOLDOWN_BETA2=0.999 AUTO_STOP_DELAY=1800 AUTO_STOP=1 bash scripts/h8_3090.sh`, output in `runs/h8_decay9155_b2_0.999`. All'update 9.600: 87.392 tok/s, LR 5,71e-4 (scende come previsto), picco 19,16 GiB. Fine prevista ≈23:05; il download automatico (`fetch_results.ps1`) gira sul PC.
- **Avanzamento 18:58 (update 11.460, 84,3k tok/s):** dopo uno svantaggio iniziale rispetto a H8 semplice (+0,0058 a 9.250, probabile transitorio del cambio di β2), H8 + β2 è in pari a 10.750 e avanti da 11.000 (−0,0018) e a 11.250 (−0,0037: 3,1719 contro 3,1756). È solo un andamento intermedio: decide il finale. Fine prevista ≈23:00.
- **Avanzamento 19:58 (update 13.190, softmax completo, 76,5k tok/s):** H8 + β2 resta avanti a H8 semplice a tutte le validazioni: −0,0026 (12.000), −0,0035 (12.250), −0,0030 (12.500), −0,0034 (12.750), −0,0052 (13.000: 3,1057 contro 3,1109). Fine prevista ≈23:05.
- **Avanzamento 20:59 (update 14.870, 75,8k tok/s):** ancora avanti a H8 semplice, ma il distacco si riduce un po': −0,0044 (14.000), −0,0037 (14.250), −0,0029 (14.500), −0,0032 (14.750: 3,0738 contro 3,0770). Serve un margine finale di almeno 0,0004. Fine prevista ≈23:05.

## 2026-11-30 — Previsione per H8 + β2 (scritta alle 21:30, prima del risultato) e controllo di H9

- **Previsione, fissata prima del risultato:** H8 + β2 finisce solo ≈0,0002 sotto H8 semplice, con CE finale ≈3,0084. Il **target viene mancato di ≈0,0002**, e per la regola già scritta il risultato è "entro ±0,0005: nessun effetto misurabile di β2".
- Due stime indipendenti danno lo stesso numero:
  1. **Rapporto con il distacco H8–reference.** Il distacco di β2 è rimasto ≈10% del distacco tra H8 e la reference: 0,0052 / 0,0509 = 0,10 a 13.000; 0,0032 / 0,0345 = 0,093 a ~15.000. Se il rapporto regge fino alla fine: 0,1 × 0,0017 ≈ 0,0002.
  2. **Distacco proporzionale al LR** (Wen et al., arXiv:2410.05192v3, Teor. 3.4–3.5). Nel quadro "river valley" la parte di loss dovuta al rumore (la "collina") è proporzionale al LR corrente. Una modifica che riduce solo il rumore lascia quindi un distacco ∝ LR, che sparisce quando il LR arriva a zero. Il distacco diviso per il fattore di LR del ramo è quasi costante: 0,0090 (13.000), 0,0093 (14.000), 0,0083 (14.250), 0,0070 (14.500), 0,0082 (14.750), cioè ≈0,0085.
- **Valori attesi** (distacco ≈ −0,0085 × fattore di LR): −0,0021 a 16.000; −0,0019 a 16.250; −0,0012 a 17.000; −0,0003 a 18.000; ≈0 a 18.310.
- **Come leggere l'aggiornamento delle 22:00:**
  - distacco ≈ −0,002 a 16.000–16.250 → previsione confermata;
  - distacco ancora ≈ −0,003 o più → una parte dell'effetto di β2 è progresso vero (il "fiume") e sopravvive al cooldown, quindi il target torna possibile.
- **Conseguenza generale:** una modifica attiva solo nel cooldown che riduce il rumore non sposta il finale. Per abbassare la CE finale servono modifiche che aumentano il progresso nella fase ad alto LR (Wen et al.), oppure che cambiano lo schedule stesso, come H8.
- **H9 (H8 + forma 1−√ dall'update 9.155): controllo gratuito sul simulatore prima della run → prevista negativa, non si lancia.**
  - Idea: sommare le due leve di schedule che sulla 3090 hanno dato un segno positivo (H8 −0,0017; 1−√ −0,0008).
  - Simulatore (`scripts/simulate_schedule.py`, adattato sul cooldown della reference, RMSE 0,0015). CE finale prevista rispetto alla reference, cooldown da 9.155 con LR = (1 − x)^p:

    | Forma | Δ previsto rispetto alla reference |
    |---|---:|
    | p = 0,75 | −0,0024 |
    | **p = 1 (lineare, cioè H8)** | **−0,0040** |
    | p = 1,25 | −0,0035 |
    | p = 1,5 | −0,0022 |
    | p = 2 | +0,0012 |
    | 1−√ (H9) | −0,0018 |

  - Per il simulatore, con un cooldown del 50% la forma migliore è quella lineare: 1−√ perde ≈0,0022 rispetto a H8. Il simulatore sopravvaluta i guadagni (×2–2,5), e aveva già sopravvalutato proprio 1−√ (−0,0020 previsto, −0,0008 misurato). L'errore va quindi nella direzione sfavorevole a H9.
  - È coerente con Tissue et al. (arXiv:2408.11029v2, Sez. 4.6): 1−√ batte il coseno con un annealing del 10%, ma perde con uno del 50%.
  - Neanche partire prima aiuta: lineare da 7.000 dà −0,0034, contro −0,0040 da 9.155.
  - **Decisione:** H9 resta nella proposta con la sua previsione, ma non si spende GPU. A LR di picco fisso l'asse "forma e inizio del cooldown" sembra esaurito. Resta il cambio del LR di picco con decadimento fino a zero su tutta la run (Bergsma et al., arXiv:2502.15938), che però richiede run complete.
- **Paper letti per le prossime ipotesi** (tutti gli ID verificati; alcune appendici solo da riassunto):
  - Wen et al., arXiv:2410.05192v3: il rumore della fase ad alto LR sparisce nel cooldown, il progresso resta → le modifiche utili agiscono nella fase stabile.
  - Tissue et al., arXiv:2408.11029v2, e Luo et al., arXiv:2503.12811v1: leggi che prevedono la curva di loss dallo schedule; candidate a sostituire il simulatore convesso (solo CPU).
  - Bergsma et al., arXiv:2502.15938v2 (ICLR 2025): decadimento lineare a zero su tutta la run, ma con il LR di picco ritarato; richiede più run complete.
  - Bergsma et al., arXiv:2505.13738v2, e Wang & Aitchison, arXiv:2405.13698v3: weight decay come scala temporale; indicano più weight decay (AdamW ≈0,4, Muon ≈0,33). Non testato con Muon.
  - Marek et al., arXiv:2507.07101v4 (NeurIPS 2025): β2 va scalato con il batch per tenere fissa l'emivita in token (0,95 a 163.840 token/update → ≈2,2M token).
  - Sanyal et al., arXiv:2306.03241v2 (LAWA), e Hägele et al. Sez. 4.1 (SWA): la media dei pesi non aiuta quando il LR arriva a zero → **scartata**.
- **Scelta del team: H10 = H7 sulla 3090 con LR costante e β2 a emivita costante durante la rampa** (Marek et al.). Rampa proporzionale a quella locale: `--batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant`. Ipotesi, regola di decisione e piano completi nelle proposte. L'opzione `--batch-ramp-beta2 halflife` va ancora implementata; prima della 3090 si fa l'ablazione locale (β2 fisso contro emivita) insieme alle repliche sui seed 42 e 2024.

## 2026-11-30 — H10 implementata: `--batch-ramp-beta2 halflife`

- **Codice (non committato):**
  - `train.py --batch-ramp-beta2 fixed|halflife` (default `fixed` = H7 com'è). Con `halflife`, durante la rampa il gruppo AdamW usa β2 = β2^(1/split): 0,9873 con split 4, 0,9747 con split 2. Fuori dalla rampa torna il β2 normale; Muon e β1 restano invariati.
  - Si combina con `--cooldown-beta2`: prima si sceglie il β2 della fase, poi si applica la regola della rampa.
  - Richiede `--batch-ramp`, altrimenti si blocca all'avvio.
  - Al resume, un checkpoint salvato dentro la rampa ricarica i suoi β. Cambiare la regola di β2 della rampa viene rifiutato con un messaggio chiaro, *prima* del caricamento dell'ottimizzatore. Prima il rifiuto arrivava dal controllo di `muon.py` ("Muon checkpoint mismatch for betas"), meno chiaro.
  - Il log di training registra `adamw_beta2` a ogni passo loggato.
  - 2 nuovi test unitari (valori di β2, emivita in token uguale, combinazione con il cooldown, controllo del resume, compatibilità con i checkpoint H7 vecchi) e il default nel test dei flag. Suite completa in WSL: **49/49 OK**. Su Windows i test nuovi passano; 2 test non legati alla modifica falliscono per l'ambiente (file bloccato da Windows e `huggingface_hub` mancante).
- **Prova sulla 3070 Ti** (dati `local_1h_138m`, rampa `10000000:4,30000000:2`, LR costante, `halflife`; output in `/tmp`, non nei `runs/`):
  - Avvio: "split x4 … AdamW beta2 0.9873", "split x2 … AdamW beta2 0.9747".
  - Run da zero, 12 update: `adamw_beta2` = 0,987259 a ogni update, loss da 9,3614 a 8,6321, ≈37–38k tok/s, picco 3,91 GiB. LR del primo update 9,68e-6 (regola costante, come previsto).
  - Ripresa da `latest.pt` (update 8, dentro la rampa): nessun errore sui β; loss degli update 9–12 uguali alla run da zero entro **6e-5** (8,91433/8,91434; 8,85448/8,85454; 8,74255/8,74255; 8,63210/8,63213), sotto il rumore del resume misurato prima (≤1e-4).
  - Ripresa con `--batch-ramp-beta2 fixed` dallo stesso tipo di checkpoint: rifiutata con "Resume batch-ramp mismatch; keep --batch-ramp/--batch-ramp-lr/--batch-ramp-beta2 unchanged".
  - Nota: `--stop-after-steps` conta gli update fatti nel processo, non l'update a cui fermarsi (la ripresa ne ha fatti 12, fino al 20).
- **H10-local lanciato** (`~/h10local.sh` in WSL, log `~/h10local.log`; il `train.py` della copia WSL è stato allineato a quello del PC, che differiva solo per questa modifica; 20/20 test OK lì). Per mancanza di tempo solo 2 run in sequenza, ≈1,2 h ciascuna:
  1. `runs/local1h_h10_halflife`: rampa a LR costante + `--batch-ramp-beta2 halflife`, seed 1337. Si confronta con `local1h_ramp_constant` (finale 3,7849): cambia solo β2.
  2. `runs/local1h_ramp_constant_s42`: rampa a LR costante con β2 fisso, seed 42. Si confronta con `local1h_s42_baseline` (finale 3,9002): replica del guadagno della rampa.
  - Il seed 2024 è rinviato: con 2 seed il risultato è "replicato, preliminare", senza stima della dispersione.
  - **Regola di decisione (fissata prima del risultato):**
    - run 1 almeno pari a β2 fisso (finale ≤ 3,7849 + 0,006, cioè entro la variazione tra seed della baseline) → sulla 3090 si usa `halflife`; altrimenti β2 fisso;
    - run 2 con un guadagno sulla baseline seed 42 di almeno 0,03 (5× la variazione tra seed) → si procede con H10 sulla 3090; se il guadagno sparisce, H10 sulla 3090 non si lancia.
- **Avanzamento 21:59 (update 16.530, 76k tok/s):** il vantaggio su H8 semplice si è stabilizzato: −0,0032 (15.500), −0,0028 (15.750), −0,0037 (16.000), −0,0038 (16.250), −0,0039 (16.500: 3,0342 contro 3,0381). Se resta ≈0,003, il target viene superato già alla validazione 18.000 o 18.250 (H8 semplice: 3,0114 e 3,0087) e il finale sarebbe ≈3,005. Fine prevista ≈23:05.

## 2026-11-30 — Risultato H8 + β2 = 0,999 nel cooldown: TARGET RAGGIUNTO

- **Run:** ramo da `mix_start.pt` sulla 3090, avviato alle 17:37 e finito alle 23:03, exit 0. Pacchetto scaricato in automatico in Downloads; log copiati in `runs/3090_h8b2/`. L'istanza si ferma da sola (stop, non destroy) 30 minuti dopo la fine.
- **Numeri (dai log):**
  - primo attraversamento all'update **18.000: CE 3,006213 ≤ 3,0081612** (`target.pt` salvato; 18.856,5 s di processo del ramo);
  - **finale 3,003175**, cioè **−0,0054 rispetto a H8 semplice** (3,008566) e **−0,0071 rispetto alla reference** (3,010252);
  - throughput uguale a H8 semplice (85,1k / 76,0k tok/s); picco 19,42 GiB.
- **Andamento:**
  - dietro a H8 semplice subito dopo il cambio di β2 (+0,0058 a 9.250);
  - in pari verso 10.500–10.750;
  - poi avanti sempre: circa −0,003 fino a 16.500, e alla fine il distacco **cresce** (−0,0046 a 17.000, −0,0052 a 18.000, −0,0054 finale).
- **Cosa impariamo:** la previsione aggiornata delle 21:30 era sbagliata. Diceva che il guadagno sarebbe sparito con il LR (≈−0,0003 a 18.000), secondo l'idea di Wen et al. di una modifica che riduce solo il rumore. Invece il guadagno di β2 si accumula proprio a LR basso, come riportato da Dremov et al. Questo indebolisce anche la motivazione di H10, scritta come "β2 nel solo cooldown probabilmente non sposta il finale".
- **Regola di decisione:** CE finale ≤ target → **run di conferma ininterrotta H8 + β2 da zero** (≈10 h, ≈2,3 $) per il timer della Traccia C. Non è ancora lanciata: serve l'ok del team.
- **Cautele:** un solo seed; il rumore tra seed sulla 3090 non è misurato; la reference non raggiunge il target, quindi il confronto è "raggiunto contro non raggiunto".

## 2026-11-30 — Accorciare la run H8 + β2? PROTOCOL e stima con il simulatore

- **Perché:** H8 + β2 finisce 0,005 sotto il target, ma in tempo guadagna solo ≈11 min (attraversa a 18.000 invece che alla fine). Per la Traccia C il margine di loss va "speso" usando meno token.
- **Cosa dice `docs/PROTOCOL.md`:**
  - :17 2.999.910.400 token sono il **limite massimo** per B/C: usarne meno è permesso.
  - :62 per A–C vanno conservati byte, tokenizer, ordine dei dati e **confini del mix** (1,5B e 2,1B token); un cambio di schedule del LR è permesso se controllato e documentato.
  - :44–46 vale solo una validazione programmata (ogni 250 update + quella finale); niente interpolazioni.
  - :58 per la dichiarazione finale serve una run ininterrotta.
  - **Zona grigia da dichiarare:** accorciando, l'ultima fase di dati (mix 50/25/25 da 12.817) diventa più corta. L'ordine resta un prefisso dello stesso flusso e i confini non si spostano, ma la quota totale di dati L3 scende. Lo etichetterei come cambio di schedule (budget di token ridotto) dichiarato in evidenza, e se possibile lo chiederei al docente.
- **Come si fa in `train.py`:** `--decay-tokens` più piccolo (il controllo dei cicli del mix è sempre soddisfatto: pattern di 4 microbatch, accumulo 4). Per totale T: `--decay-tokens (T-12817)*163840`, cioè 767.262.720 per T = 17.500. Un **ramo** da `mix_start.pt` oggi viene rifiutato ("Resume schedule mismatch for decay_steps/total_steps"): servirebbe un'eccezione controllata come quella di `--decay-start-tokens`.
- **Stima** (`scratchpad/shorten.py`): CE finale = finale misurato di H8 + β2 (3,003175) + differenza del modello tra LR lineare 9.155→T e 9.155→18.310. Tre adattamenti del modello:
  - sul cooldown della reference (RMSE 0,0015) e sul ramo H8 (RMSE 0,0013) concordano: **pareggio a T ≈ 17.250** (94% dei token, margine +0,0003/+0,0005, troppo sottile); **T = 17.500** (95,6%) dà ≈3,0066 (margine ≈+0,0015); 17.000 non basta (−0,0006/−0,0009);
  - adattato sul ramo H8 + β2 stesso dice 16.500, ma lo stesso modello sbaglia H8 − ref di 7× (−0,0124 contro −0,0017): scartato come troppo ottimista.
  - Finora il simulatore ha previsto bene le *perdite* e sopravvalutato i *guadagni*; accorciare è una perdita, quindi la stima è di quelle di cui si è fidato di più.
- **Guadagno atteso:** T = 17.500 → ≈0,5 h in meno rispetto a una run piena, ≈5% di ≈10 h (≈0,3 h rispetto all'attraversamento a 18.000 della run piena). È dello stesso ordine del rumore sui tok/s tra run (≈4%), quindi sarebbe un guadagno modesto e da presentare con cautela.
- **Proposta (non lanciata):** run H8 + β2 con T = 17.500. Prima: eccezione per il ramo in `train.py` e un ramo da `mix_start.pt` (≈4,9 h) per verificare la previsione, poi la run di conferma ininterrotta con T = 17.500 invece di quella piena.
- **Decisione del team (stessa sera):** il ramo corto **non si implementa ancora**. Entra nelle proposte come **H11** (sezione dedicata + riga `H11-branch` nel ledger), con previsione T = 17.500 ≈3,0066, regola di rifiuto (manca il target o margine < 0,0005) e piano in tre passi (eccezione controllata in `train.py`, ramo da `mix_start.pt` ≈4,9 h, poi conferma con T = 17.500).
- **Chiarimento sul merito:** il tempo risparmiato viene dall'usare meno token, ma è reso possibile solo da H8 + β2. Accorciare peggiora sempre la loss: la reference non arriva al target nemmeno con il 100% dei token, H8 + β2 ci arriva (secondo la stima) anche con il 95,6%. Nella relazione va scritto che la run accorciata usa meno token.

## 2026-11-30 — H10-local, risultato della run 1 (β2 a emivita)

- **Risultato run 1 (`local1h_h10_halflife`, 21:55–23:09, `status=complete`):**

  | Update | β2 a emivita | β2 fisso (`local1h_ramp_constant`) | Baseline | Emivita − fisso |
  |---:|---:|---:|---:|---:|
  | 200 | 5,0006 | 4,9936 | 5,7499 | +0,0070 |
  | 400 | 4,2955 | 4,2888 | 4,7541 | +0,0066 |
  | 600 | 3,9680 | 3,9635 | 4,1356 | +0,0045 |
  | 800 | 3,7984 | 3,7961 | 3,9071 | +0,0023 |
  | **840 (finale)** | **3,7869** | **3,7849** | **3,8941** | **+0,0020** |

  - β2 a emivita è dietro al β2 fisso in tutte le validazioni, ma di poco, e il distacco si chiude verso la fine (da +0,020 all'update 100 a +0,0020). Il distacco finale è un terzo della variazione tra seed della baseline (0,006): **nessuna differenza misurabile**.
  - Rispetto alla baseline: −0,1072 (con β2 fisso era −0,1092).
  - Stabilità uguale: norma massima del gradiente 1,465 contro 1,464; nessun NaN. Tempo di training 4.371 s contro 4.175 s, dentro il rumore della macchina locale.
  - **Regola di decisione:** 3,7869 ≤ 3,7849 + 0,006, quindi formalmente "almeno pari" → per la regola sulla 3090 si usa `halflife`. Nota: il segno è leggermente sfavorevole e il guadagno atteso da Marek et al. non si vede in questo regime (0,7 token/parametro); per la 3090 le due varianti sono equivalenti per quanto si può misurare qui.
- La run 2 (`local1h_ramp_constant_s42`) è partita alle 23:09; fine prevista ≈00:20.

## 2026-12-01 — H10-local, risultato della run 2 (replica della rampa, seed 42)

- **Run:** `local1h_ramp_constant_s42`, 23:09–00:24, `status=complete`. Rampa a LR costante con β2 fisso, seed 42; si confronta con `local1h_s42_baseline` (stesso seed, senza rampa). Log copiati in `runs/local1h_ramp_constant_s42/` (e `runs/local1h_h10_halflife/` con launcher e log della coda).
- **Risultati (CE di validazione):**

  | Update | Rampa, seed 42 | Baseline, seed 42 | Guadagno seed 42 | Guadagno seed 1337 |
  |---:|---:|---:|---:|---:|
  | 175 (≈fine rampa) | 5,1257 | 5,9119 | −0,786 | −0,796 |
  | 400 | 4,3038 | 4,7690 | −0,465 | −0,465 |
  | 600 | 3,9672 | 4,1439 | −0,177 | −0,172 |
  | 800 | 3,7966 | 3,9130 | −0,116 | −0,111 |
  | **840 (finale)** | **3,7850** | **3,9002** | **−0,1152** | **−0,1092** |

  - **Il guadagno si replica:** −0,1152 con il seed 42 contro −0,1092 con il seed 1337, con una curva quasi identica in ogni fase. Su 2 seed: −0,112 ± 0,003. È ≈19× la variazione tra seed della baseline (0,006).
  - La rampa scende sotto la CE finale della baseline (3,9002) già all'update **675** (≈110,6M token), cioè con ≈20% di token in meno, come per il seed 1337. È un punto a metà cooldown: indicazione, non attraversamento valido per il protocollo.
  - Stabilità: norma massima del gradiente 1,39 contro 1,24 della baseline; nessun NaN. Tempo di training 4.490 s contro 4.112 s (+9%; con il seed 1337 il braccio costante era dentro il rumore della macchina: da ricontrollare sulla 3090, dove il micro-batch non cambia).
- **Regola di decisione** (guadagno ≥ 0,03 → si procede con H10 sulla 3090): **soddisfatta** (0,115).
- **Conclusione H10-local:**
  - la rampa a LR costante dà un guadagno grande e replicato in questo regime (0,7 token/parametro);
  - β2 a emivita non cambia nulla di misurabile (run 1): sulla 3090 vanno bene entrambe le varianti; per la regola si userebbe `halflife`;
  - resta il limite principale: non dice quanto del guadagno sopravvive a 20 token/parametro. Lo dirà solo la run H10 sulla 3090.
- **Priorità:** la run di conferma ininterrotta di H8 + β2 viene prima. H10 sulla 3090 (≈10 h) è il passo successivo, come leva per aumentare il margine; poi il ramo H10 + H8 + β2 dal suo `mix_start.pt`.

## 2026-12-04 — Ricerca bibliografica: nuove ipotesi H12–H17

- **Perché:** H8 + β2 raggiunge il target in un ramo; servono altre leve che abbassino la CE finale per token, perché i tok/s sono saturi. Ricerca ampia su ottimizzatori, weight decay, architettura e schedule (ID arXiv verificati sulle pagine degli abstract; risultati letti da abstract/HTML, non replicati).
- **Controllo sui nostri log prima di scegliere:** la norma mediana del gradiente **non sale** alla fine (reference 0,222 a 9–10k → 0,215 a 18k; H8 + β2 0,217 → 0,224). Quindi AdamC / weight decay corretto (Defazio, arXiv:2506.02285) non ha un problema da correggere qui → scartata.
- **Proposte (dettagli, previsioni e regole nelle proposte e nel ledger):**
  - Nel solo cooldown, come rami da `mix_start.pt`: **H12** β2 = 0,9999 con correzione del bias neutralizzata (estende l'unica leva riuscita); **H13** momentum di Muon 0,95 → 0,98 nel cooldown (speculativa).
  - Su tutta la run, prima in locale (soglia 0,03): **H14** cautious weight decay su Muon (arXiv:2510.12402); **H15** value residual learning (arXiv:2410.17897, dichiara −20,3% di dati a pari loss); **H16** NorMuon (arXiv:2510.05491, −11% di passi rispetto a Muon a 1,1B); **H17** gate per testa dopo l'attenzione (arXiv:2505.06708). Sono gli ingredienti della ricetta IMU-1 (arXiv:2602.02522) che ci mancano.
- **Scartate con motivo:** AdamC (meccanismo assente), WSM / EMA (media dei pesi inutile con LR a zero), Polar Express / Gram NS (ottimizzatore 1,7% dello step), warmup della lunghezza di sequenza (cambio di ordine dei dati, più vicino a D), value embedding (fuori dalla fascia di parametri), logit soft-capping (evidenza debole), ritaratura del LR di picco (troppe run complete).
- **Ordine suggerito:** H12 → H13 → pilot locali H15, H14, H16 → le migliori insieme a H10 sulla 3090. Niente implementato; la run di conferma H8 + β2 resta la priorità.

## 2026-12-04 — CHIARIMENTO: da dove vengono gli ≈11 minuti

> **Gli ≈11 minuti vengono dalla configurazione H8 + β2, cioè DUE opzioni usate INSIEME:**
> 1. `--decay-start-tokens 1500000000` (**H8**: il LR inizia a scendere all'update 9.155 invece che a 12.817);
> 2. `--cooldown-beta2 0.999` (**β2**: da quell'update il β2 di AdamW passa da 0,95 a 0,999).
>
> Run: `runs/3090_h8b2/h8_decay9155_b2_0.999` (ramo da `mix_start.pt`, RTX 3090, seed 1337, 30/11).

- **Cosa sono gli 11 minuti:** quella run supera il target alla validazione dell'update **18.000** (CE 3,006213) invece di arrivare a fine run (18.310): 310 update × ≈2,15 s ≈ **11 minuti** su ≈10 ore (≈1,7%). È sotto il rumore tra run (≈4% sui tok/s) e viene da un ramo, quindi **non è ancora un tempo valido per la Traccia C**.
- **Quanto pesa ciascuna opzione** (CE finale, stesse condizioni):
  - reference (nessuna delle due): 3,010252 → target **non raggiunto**;
  - solo H8: 3,008566 → **non raggiunto** (manca 0,0004);
  - **H8 + β2: 3,003175 → raggiunto** (all'update 18.000).
  - Quindi, dato H8, è **β2 la parte decisiva** (−0,0054). **β2 da solo, senza H8, non è mai stato provato**: non sappiamo se basterebbe.
- **Il guadagno non viene da tok/s più alti:** H8 + β2 va alla stessa velocità della reference (85,1k / 76,0k tok/s nel cooldown). Viene da una loss più bassa a parità di token.

## 2026-12-04 — H15 (value residual) implementata e pilot locale lanciato

- **Scelta:** tra le nuove ipotesi provabili in locale, H15 è quella con il guadagno dichiarato più grande (Zhou et al., arXiv:2410.17897: stessa loss con il 20,3% di dati in meno) e il costo più basso.
- **Codice (non committato):**
  - `model.py`: `MiniPLEConfig.value_residual` (default `False` = ricetta). Se attivo, i layer dal 2° al 18° calcolano `v = a·v + b·v_primo_layer`, con `a`, `b` appresi (inizio 0,5 e 0,5): **+34 parametri** (146.496.050, dentro la fascia). Il primo layer passa i suoi value invariati.
  - `train.py --value-residual` (default spento). È un cambio di architettura: riprendere un checkpoint con il flag diverso viene rifiutato con un messaggio chiaro.
  - Gli scalari `a`, `b` sono parametri 1-D, quindi finiscono nel gruppo AdamW (LR 6e-4, nessun decay).
  - Test: `tests/test_value_residual.py` (6 test). Verificano: modello di default identico alla ricetta (146.496.016 parametri); +2 scalari per layer dopo il primo; con `a = 1`, `b = 0` l'uscita è **identica** alla ricetta (entro 1e-6); il gradiente arriva agli scalari; gradient checkpointing uguale; i vecchi checkpoint si caricano con il flag spento. Suite completa in WSL: **55/55 OK**; `check_starter` PASS.
- **Pilot:** `runs/local1h_h15_vr`, stessa configurazione `local1h` della baseline (840 update, seed 1337, `local_1h_138m`); cambia solo `--value-residual`. Si confronta con `local1h_baseline` (finale **3,8941**). Durata ≈1,2 h.
- **Regola di decisione (fissata prima del risultato):** guadagno = baseline − H15 sulla CE finale.
  - **≥ 0,03** (5× la variazione tra seed, 0,006): candidata per la 3090; prima si replica con il seed 42 (baseline 3,9002).
  - **tra 0,006 e 0,03:** debole; si replica con il seed 42 prima di decidere.
  - **≤ 0,006 o peggio:** negativa in questo regime.
  - Costo in tok/s: si guarda ma non decide, perché sul PC sono aperti altri programmi che usano la GPU (sfondi animati, emulatore Android): i tempi locali sono rumorosi.
- **Risultato pilot H15 (`runs/local1h_h15_vr`, 13:15–14:30, `status=complete`; log copiati in `runs/local1h_h15_vr/`, senza checkpoint né cache):**

  | Update | H15 | Baseline (seed 1337) | Differenza |
  |---:|---:|---:|---:|
  | 200 | 5,7464 | 5,7499 | −0,0034 |
  | 425 (picco) | 4,5695 | 4,6727 | −0,1032 |
  | 575 (inizio cooldown) | 4,1598 | 4,2157 | −0,0559 |
  | 700 | 3,9614 | 3,9938 | −0,0325 |
  | **840 (finale)** | **3,8703** | **3,8941** | **−0,0238** |

  - Andamento: in pari fino a ≈200 (le proiezioni di uscita dell'attenzione partono da zero), poi vantaggio fino a −0,103 a 425; da lì si riduce, soprattutto nel cooldown, e finisce a −0,0238.
  - H15 scende sotto la CE finale della baseline (3,8941) già alla validazione **800** (3,8817): ≈5% di token in meno. È un'indicazione: in questo regime le validazioni di metà cooldown non sono attraversamenti validi per il protocollo.
  - Stabilità: norma massima del gradiente 1,286 (uguale alla baseline), nessun NaN.
  - Velocità: identica fino all'update 600 (31,5k tok/s per entrambe). Dopo H15 scende a ≈24,9k mentre la baseline restava a ≈29k: stesso modello prima e dopo, quindi è carico esterno sulla GPU (programmi aperti sul PC), non H15. Tempo di training 4.449 s contro 4.204 s, non usabile come misura del costo.
- **Regola di decisione:** guadagno 0,0238, cioè tra 0,006 e 0,03 → **debole: si replica con il seed 42** (baseline seed 42: 3,9002) prima di decidere. È ≈4× la variazione tra seed, quindi probabilmente reale, ma sotto la soglia per la 3090.
- **Confronto con la rampa del batch (H10-local):** −0,024 contro −0,11. H15 è più piccola, ma è un cambio diverso e combinabile (architettura contro schedule del batch).
- **Replica H15 con seed 42 lanciata** (`runs/local1h_h15_vr_s42`, stessa configurazione, `--seed 42 --value-residual`), confronto con `local1h_s42_baseline` (3,9002). **Regola (fissata prima del risultato):** se anche con il seed 42 il guadagno è > 0,006, H15 è **replicata**; con la media dei due seed ≥ 0,02 diventa candidata da combinare (H10 + H15) sulla 3090, altrimenti resta un effetto piccolo e non si spende GPU. Se il guadagno con il seed 42 è ≤ 0,006, H15 è **non replicata** → negativa.
- **Risultato replica H15 con seed 42 (`runs/local1h_h15_vr_s42`, 14:47–15:59, `status=complete`; log in `runs/local1h_h15_vr_s42/`):**

  | Update | H15 s42 | Baseline s42 | Diff. s42 | Diff. s1337 |
  |---:|---:|---:|---:|---:|
  | 200 | 5,7471 | 5,7517 | −0,0045 | −0,0034 |
  | 425 (picco) | 4,5745 | 4,6928 | −0,1184 | −0,1032 |
  | 575 | 4,1577 | 4,2251 | −0,0674 | −0,0559 |
  | 700 | 3,9598 | 4,0010 | −0,0413 | −0,0325 |
  | **840 (finale)** | **3,8695** | **3,9002** | **−0,0307** | **−0,0238** |

  - Stessa forma di curva del seed 1337 in ogni fase (in pari fino a ≈200, picco a 425, riduzione nel cooldown), con un vantaggio ≈20% più grande.
  - H15 scende sotto la CE finale della baseline già alla validazione 775 (seed 42; ≈8% di token in meno) e 800 (seed 1337; ≈5%). Solo indicazione.
  - Stabilità: norma massima del gradiente 1,239 (uguale alla baseline), nessun NaN.
- **Regola di decisione:** guadagno seed 42 = 0,031 > 0,006 → **H15 REPLICATA**. Media dei due seed: **−0,027 ± 0,003** (≈4,5× la variazione tra seed della baseline) ≥ 0,02 → **candidata da combinare sulla 3090** (con H10 e/o con H8 + β2).
- **Attenzione al costo in tempo (NON risolto):** in entrambe le run H15 ha impiegato ≈5,8% di tempo di training in più (4.449 contro 4.204 s; 4.349 contro 4.110 s). Nella run seed 1337 a parità di update 600 i tok/s erano identici, e il PC aveva programmi che usano la GPU, quindi è probabile che sia carico esterno — ma è la stessa cifra due volte, quindi non si può escludere un costo vero. Per la Traccia C conta: un costo del 5–6% mangerebbe il ≈5–8% di token risparmiati. **Prima della 3090 serve un A/B di velocità pulito** (baseline e H15 back-to-back, programmi chiusi, poche centinaia di update; oppure 300 update sulla 3090).

## 2026-12-04 — H15: A/B di velocità pulito (3070 Ti)

- **Perché:** nei due pilot H15 aveva impiegato ≈5,8% di tempo in più; per la Traccia C un costo così annullerebbe il risparmio di token. Bisognava separare il costo vero dal carico esterno sulla GPU.
- **Come (`runs/local_h15_speed_ab/h15speed.sh`):** 4 run brevi una dopo l'altra, in ordine alternato per cancellare le derive del PC (programmi aperti invariati, GPU quasi ferma all'avvio: 0–4%):
  1. fase stabile da zero, 80 update: baseline, poi H15;
  2. cooldown con softmax completo, ripresa dai rispettivi `stage1_end.pt`, 60 update: H15, poi baseline.
  - Si confronta la mediana dei tok/s per finestra di 10 update, escluse le due finestre con la compilazione. Run limitate (`--stop-after-steps`), nessun checkpoint; cartelle di output cancellate.
- **Risultati (16:15–16:46):**

  | Fase | Baseline (mediana tok/s) | H15 (mediana tok/s) | H15 rispetto alla baseline |
  |---|---:|---:|---:|
  | Stabile (P = 10.240) | 37.964 (34.897–39.696) | 38.438 (34.497–39.072) | **+1,2%** |
  | Cooldown (softmax completo) | 31.531 (28.799–32.292) | 31.279 (28.677–31.455) | **−0,8%** |

- **Conclusione: nessun costo di velocità misurabile.** Le differenze (+1,2% / −0,8%) sono molto più piccole dell'oscillazione tra finestre della stessa run (≈±6%). Nel cooldown H15 va a ≈31k tok/s, non ai 24,9k del pilot: il ≈5,8% in più dei pilot era **carico esterno sulla GPU**, non H15. Coerente con il costo atteso (2 scalari e una somma per layer).
- **Quindi per H15 resta:** guadagno replicato −0,027 ± 0,003 sulla CE finale (2 seed) a velocità invariata → in locale raggiunge la CE finale della baseline con ≈5–8% di token in meno. **Candidata da combinare sulla 3090.** Limite principale: regime locale a 0,7 token/parametro; quanto sopravvive a 20 token/parametro lo dice solo la 3090.

## 2026-12-04 — Stima ipotetica: H15 trasferita pari pari sulla 3090

- **Ipotesi (ottimistica, non misurata):** sulla 3090 H15 dà lo stesso −0,027 di CE che dà in locale, sommato a H8+β2.
- **Calcolo** (curva di `runs/3090_h8b2/h8_decay9155_b2_0.999_summary.md`): con −0,027 basta che la curva H8+β2 sia ≤ 3,03516. Succede per la prima volta alla validazione dell'update **16.500** (3,034188 − 0,027 = 3,0072), contro l'update **18.000** di H8+β2 da sola.
  - Differenza: 1.500 update × 163.840 token / 76.043 tok/s (velocità mediana nel cooldown) ≈ 3.230 s ≈ **54 minuti in più** di risparmio.
  - Con gli ≈11 minuti di H8+β2 fanno **≈65 minuti** rispetto alla reference.
- **Altra lettura (token equivalenti):** in locale H15 arriva alla CE finale della baseline con il 5–8% di token in meno. Sulla 3090 sarebbero 900–1.440 update ≈ **32–52 minuti**.
- **Avvertenze:**
  1. È un limite superiore: a 20 token/parametro il guadagno probabilmente si riduce.
  2. Le validazioni sono ogni 250 update (≈9 minuti), quindi il risparmio misurato cresce a scatti.
  3. Va verificato con una run completa da zero (circa 10 ore), perché H15 non si può attivare su un ramo ripreso da checkpoint.

## 2026-12-04 — Piano 3090 H8+β2+H15 messo da parte; si torna ai pilot locali

- La 3090 per ora non è disponibile. Il piano della run combinata H8+β2+H15 è **sospeso, non scartato**. Restano validi i risultati salvati:
  - H15 in locale: −0,027 ± 0,003 su 2 seed, nessun costo di velocità;
  - stima nel caso migliore sulla 3090: target all'update 16.500, ≈54 min in più di risparmio rispetto a H8+β2;
  - H15 richiede una run completa da zero (≈10 h). `scripts/h8_3090.sh` non va bene così com'è, perché fa un ramo da `mix_start.pt`.
- Prossimo passo: pilot locale di un'altra ipotesi della lista H12–H17.

## 2026-12-04 — H14 cautious weight decay: scelta e regola pre-registrata

- **Perché H14:**
  - riguarda solo l'ottimizzatore, quindi sulla 3090 si potrebbe provare anche come ramo da checkpoint, più economico di una run da zero;
  - non aggiunge iperparametri e costa poco da implementare;
  - il paper (Chen et al., arXiv:2510.12402) riporta loss finale più bassa anche con Muon.
- **Cosa cambia:** il weight decay di Muon (0,1) si applica solo alle coordinate in cui l'update e il peso hanno lo stesso segno, `x ← x − η(u + λ·1[u·x ≥ 0]·x)`. Il gruppo AdamW non è toccato, perché il suo decay è già 0.
- **Setup:** identico a `runs/local1h_baseline` (local1h, 840 update, seed 1337, CE finale 3,8941). Cambia solo `--cautious-weight-decay`.
- **Regola, scritta prima del risultato** (soglia = spread tra seed, 0,006):
  - CE finale ≤ 3,8881 → **promettente**, si replica con il seed 42 (baseline 3,9002);
  - tra 3,8881 e 3,9001 → **neutra**, nessuna replica, va nel registro;
  - > 3,9001 → **negativa**, va nel registro.
  - Velocità: la mediana dei tok/s deve restare entro ±3% della baseline. Se la run appare più lenta, si rifà l'A/B pulito prima di concludere.

## 2026-12-04 16:54 — H14 implementata e lanciata

- **Codice:**
  - `muon.py`: `update_bucket(..., cautious)` calcola la maschera `u·x ≥ 0` e applica il decay solo dove la maschera è vera;
  - `MuonAdamW(cautious_weight_decay=...)` salva il flag nel gruppo Muon;
  - un checkpoint vecchio senza la chiave si carica come decay normale; cambiare il flag in un resume dà errore;
  - `train.py`: nuovo flag `--cautious-weight-decay`; il log stampa `decay=0.1 (cautious)`.
- **Test:** `tests/test_cautious_weight_decay.py` (4 test): flag spento identico alla ricetta, formula del paper, il decay non supera mai quello normale, flag e controlli di resume. Suite completa: 59 OK; check_starter PASS.
- **Pilot:** `runs/local1h_h14_cwd` (seed 1337, 840 update, ≈1,2 h), partito alle 16:54. Parametri 146.496.016, invariati.

## 2026-12-04 18:05 — H14 (cautious weight decay): risultato NEUTRO

- Run `runs/local1h_h14_cwd`: 840/840 update, exit 0, status complete. Log copiati senza checkpoint né cache.
- **CE finale 3,8940, baseline 3,8941 → −0,0001.** Per la regola pre-registrata (≤ 3,8881 promettente) è **neutra**. Nessuna replica con il seed 42.
- **Andamento:** H14 è rimasta quasi sempre leggermente sotto la baseline, da −0,002 a −0,005 nella fase stabile (con picchi isolati a −0,019 e +0,022). Nel cooldown il vantaggio si è ridotto a −0,0015 e poi a −0,0001. È coerente con il meccanismo: con l'LR che va a 0 il weight decay non conta più. Il piccolo effetto della fase stabile non arriva alla CE finale.
- **Velocità:** tempo di training totale 4.283 s contro 4.204 s (+1,9%). Mediane dei tok/s:

  | Fase | Baseline | H14 | Differenza |
  |---|---:|---:|---:|
  | Stabile | 36.784 | 38.032 | +3,4% |
  | Cooldown | 31.408 | 29.291 | −6,7% |

  - La regola chiedeva ±3%, quindi formalmente andrebbe fatto un A/B pulito. Non lo faccio: la maschera ha lo stesso costo in tutte e due le fasi, mentre qui una fase va più veloce e l'altra più lenta, il che fa pensare a carico esterno.
  - Soprattutto, H14 non dà nessun guadagno di CE, quindi non verrebbe adottata qualunque sia la velocità.
- **Decisione:** H14 va nel registro come risultato negativo/neutro. Il codice resta, con il flag spento di default, perché il flag spento è identico alla ricetta.

## 2026-12-04 — H16 NorMuon: algoritmo e regola pre-registrata

- **Fonte:** Li et al., arXiv:2510.05491, Algoritmo 1, letto sulla versione HTML del paper.
  1. Dopo Newton-Schulz `O`, per ogni riga (neurone di uscita) si aggiorna `v ← β2·v + (1−β2)·mean_cols(O⊙O)`.
  2. Si normalizza: `Ô = O / (√v + ε)`.
  3. Si riscala: `η̂ = 0,2·η·√(mn)/‖Ô‖_F`, cioè RMS dell'update = 0,2·η.
  4. Weight decay disaccoppiato: `η·λ·W`.
  - Nessuna correzione del bias su `v`. Il paper usa β2 = 0,95.
- **Nostre scelte (documentate):**
  - β2 = 0,95 e ε = 1e-8: il valore di ε non era nella parte del paper letta.
  - Momentum Nesterov 0,95 e coefficienti NS invariati: cambia solo la normalizzazione.
  - Ogni vista logica (q, k, v della proiezione qkv) è una matrice a sé, come già avviene per NS.
  - Lo stato aggiunge m scalari per matrice; i parametri del modello non cambiano.
  - La nostra scala Moonlight (0,2·√max(m,n)) punta già a un RMS ≈ 0,2, quindi la scala del LR resta paragonabile.
- **Regola, scritta prima del risultato** (identica a H14/H15; baseline seed 1337 3,8941, spread tra seed 0,006):
  - CE finale ≤ 3,8881 → **promettente**, si replica con il seed 42;
  - tra 3,8881 e 3,9001 → **neutra**;
  - > 3,9001 → **negativa**.
  - Velocità: se il tempo di training totale supera di più del 3% quello della baseline (4.204 s), si fa un A/B pulito prima di concludere. NorMuon aggiunge poco calcolo (una media per riga e una divisione).

## 2026-12-04 — H16 implementata e lanciata

- **Codice:**
  - `muon.py`: `update_bucket(..., second_moments)` implementa le righe 7–10 dell'Algoritmo 1;
  - nuovo stato `neuron_second_moment`: un vettore FP32 per parametro, una voce per riga;
  - il flag nel gruppo è salvato insieme a β2/ε; cambiarlo in un resume dà errore;
  - `train.py`: nuovo flag `--normuon`.
- **Test:** `tests/test_normuon.py` (4 test).
  - Flag spento identico alla ricetta.
  - Confronto riga per riga con l'Algoritmo 1, sia per m > n sia per m < n.
  - RMS dell'update = 0,2·LR al primo passo.
  - Stato, controlli di resume e checkpoint vecchi.
  - Un primo errore riguardava il test stesso: le righe con gradiente zero (q/k con `out_proj` inizializzata a zero) hanno legittimamente v = 0. Ho corretto l'asserzione.
  - Suite completa 63 OK; check_starter PASS.
- **Pilot:** `runs/local1h_h16_normuon` (seed 1337), partito alle ≈18:11 (corretto: il primo appunto diceva 18:28). Parametri 146.496.016, invariati.
  - Al lancio la GPU era al 58% di utilizzo da carico esterno, contro lo 0–4% delle run precedenti. Da tenere presente per i tempi.

## 2026-12-04 19:26 — H16 (NorMuon): risultato PROMETTENTE

- Run `runs/local1h_h16_normuon`: 840/840 update, exit 0, status complete. Log copiati senza checkpoint né cache.
- **CE finale 3,8690, baseline 3,8941 → −0,0250.** È sotto la soglia pre-registrata di 3,8881 con margine, quindi **promettente**. Come da regola, si replica con il seed 42.
  - Per confronto H15 sul seed 1337 aveva dato −0,0238.
- **Andamento:**
  - partenza molto rapida (−0,14 allo step 50 e allo step 225);
  - nella fase con il mix e nel primo cooldown il vantaggio si restringe (−0,10 → −0,04);
  - dallo step 700 si stabilizza a −0,025/−0,026 fino alla fine.
- **Token equivalenti:** H16 raggiunge la CE finale della baseline (3,8941) verso lo **step 779 su 840, circa il 7% di token in meno**.
- **Tempo (inquinato):** training totale 4.549 s contro 4.204 s (+8,2%). Mediane dei tok/s: fase stabile 33.298 contro 36.784 (−9,5%), cooldown 29.752 contro 31.408 (−5,3%).
  - Durante la run la GPU era all'86–98% di utilizzo con circa 7 GB occupati: Wallpaper Engine e Lively erano aperti. La baseline invece era girata a PC quasi fermo.
  - Il ritardo è variato nel tempo (+2% … +15% … +5% per tratto), cosa che fa pensare a carico esterno più che a un costo fisso.
  - **Anche con questo handicap**, H16 raggiunge la CE finale della baseline a ≈4.203 s, contro i 4.204 s della baseline: **a parità di tempo è già alla pari**.
- **Prossimi passi pre-registrati:**
  1. replica con il seed 42 (baseline 3,9002), con regola identica: differenza ≤ −0,006 → replicata;
  2. A/B di velocità pulito come per H15: run brevi alternate con gli sfondi animati chiusi; si confrontano le mediane dei tok/s.

## 2026-12-04 — Riassunto della giornata e previsioni per la 3090

- **Fatto oggi (3070 Ti, pilot `local1h`):**

  | Ipotesi | Esito |
  |---|---|
  | H15 value residual | replicata su 2 seed (−0,027 ± 0,003); A/B di velocità pulito: nessun costo |
  | H14 cautious weight decay | neutra (−0,0001); solo nel registro |
  | H16 NorMuon | promettente (−0,025 sul seed 1337, −7% di token); mancano seed 42 e A/B di velocità |

- **Previsioni per la 3090 (non misurate):**
  - Base misurata: H8+β2 arriva al target all'update 18.000, ≈11 min prima della reference.
  - H15 da sola, caso migliore (−0,027 trasferito pari pari): target all'update 16.500, ≈+54 min. Caso prudente (1/3 del guadagno): ≈+10–20 min.
  - H16 da sola: ordine di grandezza simile a H15, se il costo di velocità risulta trascurabile.
  - H15+H16 insieme: i guadagni non si sommano per forza (vanno provati insieme). Plausibile tra ≈20 e ≈60 min oltre H8+β2.
  - Serve una run completa da zero di ≈10 h, perché H15 cambia l'architettura e non si può attivare da un checkpoint.
- **Da fare alla prossima sessione:**
  1. H16: replica con il seed 42 e A/B di velocità, con Wallpaper Engine e Lively chiusi;
  2. se H16 regge, pilot locale H15+H16 combinate;
  3. preparare lo script per la run 3090 da zero (H8+β2 più le ipotesi confermate) con la regola pre-registrata;
  4. H17 (gate per testa) resta da provare.

## 2026-12-09 — 3090 disponibile: run combinata H8+β2+H15+H16 (regola pre-registrata)

- **Scelta dell'utente:** una sola run da zero sulla 3090 con tutte le ipotesi positive insieme (≈10,5 h, ≈2,3 $). Le altre opzioni (conferma di H8+β2 da sola, H8+β2+H15 senza H16, rami H12/H13) restano in coda.
- **Script:** `scripts/combo_3090.sh`, ricalcato su `h8_3090.sh` con gli stessi controlli (GPU 3090 non Ti, dati preparati, flag presenti, GPU libera, `AUTO_STOP` che fa solo *stop*).
  - Flag: `--decay-start-tokens 1500000000 --cooldown-beta2 0.999 --value-residual --normuon`.
  - Una run interrotta non viene ripresa, perché il timer della Traccia C deve essere un solo processo.
- **Nota:** H16 non è ancora replicata in locale (manca il seed 42) e H15+H16 non sono mai state provate insieme. Prima del lancio faccio un breve smoke test locale delle due insieme.
- **Riferimenti già misurati sulla 3090:** H8+β2 (ramo) passa il target alla validazione dell'update 18.000 (3,006213), CE finale 3,003175. La reference non lo raggiunge (3,010252).
- **Regola, scritta prima del risultato** (prima validazione programmata con CE ≤ 3,0081611946225166):
  - passa a un update **≤ 17.750** → **positiva**: la combo arriva al target prima di H8+β2 di almeno una validazione (≈9 min). Si riporta il tempo di processo a `target.pt`;
  - passa a **18.000** → **nessun guadagno misurabile** di H15+H16 rispetto a H8+β2;
  - passa a **≥ 18.250** o non raggiunge il target → **negativa**: H15/H16 non si trasferiscono o interferiscono.
  - Velocità: si confrontano le mediane dei tok/s per fase con `ref_3090` (stabile-L2 87.276, decay 76.805). Un rallentamento > 3% va riportato come costo esplicito.
  - Sicurezza: se la loss diventa NaN o la CE di validazione è peggiore della reference di più di 0,05 per due validazioni di fila prima dell'update 3.000, la run si ferma a mano.
- **Previsione, scritta prima del risultato:** passaggio tra l'update 16.500 (caso migliore, guadagni locali trasferiti per intero) e 17.750 (caso prudente). Stima centrale ≈17.250, cioè ≈25–30 min prima di H8+β2.

## 2026-12-09 — Combo lanciata sulla 3090

- **Smoke test locale:** H8+β2+H15+H16 insieme, 50 update sul calendario local1h (3070 Ti). Exit 0, 146.496.050 parametri, NorMuon attivo, β2 0,999 programmato dall'update 421, ≈37k tok/s, loss normale.
  - Un primo tentativo su un calendario accorciato era stato rifiutato da train.py: i confini delle fasi sono fissati nei dati preparati.
- **3090:** l'istanza 63029115 ha un nuovo indirizzo, 139.227.189.180:21160. Disco 43 GB liberi; `ref_3090` con i checkpoint e i dati sono presenti.
  - Prima del caricamento ho salvato una copia di `model.py`, `train.py` e `muon.py` in `backup_20261209/`.
  - Caricati `model.py`, `train.py`, `muon.py`, `scripts/combo_3090.sh` e 4 file di test. Hash identici a quelli locali.
  - Sull'istanza: 63 test OK, check_starter PASS.
- **Lancio:** 10:46:04 UTC (11:46 ora italiana), `AUTO_STOP=1 AUTO_STOP_DELAY=1800 bash scripts/combo_3090.sh`, output in `runs/combo_h8b2_h15_h16`.
  - Alle 10:51:29 una seconda invocazione dello script si è fermata da sola con "ABORT: 1 process(es) already on the GPU". Il controllo avviene prima dell'armamento dello stop automatico, quindi non ha toccato né la run né l'istanza.
- **Primi numeri (update 160):** ≈88,6k tok/s, contro 87.276 della reference nella fase stabile-L2: **nessun costo di velocità** per H15+H16 sulla 3090. Picco di memoria 19,33 GiB.

- **Combo 60% (16:35 UTC, step 11040)**: val 11000 combo 3.1634 vs ref 3.2083 (−0.0449) vs H8+β2 3.1812 (−0.0178); tempo 20858 s vs ref 21169 s (−311 s); mediana 87.0k tok/s. Contributo H15+H16 sopra H8+β2 stabile ≈ −0.018/−0.020.
- **Combo 70% (17:36 UTC, step 12870)**: val 12750 combo 3.1176 vs ref 3.1918 (−0.0743) vs H8+β2 3.1358 (−0.0183); tempo 24182 s vs ref 24524 s (−342 s). Entrata in fase full-softmax (≈78k tok/s, attesa). Margine su H8+β2 stabile ≈ −0.018.
- **18:03–18:35 UTC**: istanza Vast irraggiungibile via SSH (prima timeout TCP, poi "banner exchange" timeout); internet locale OK. Stato del job non verificabile da remoto in questo intervallo; riconnessione automatica in corso. Ultimo dato verificato resta il 70% (step 12870).
- **20:39 UTC**: l'istanza aveva cambiato IP (nuovo `223.167.245.246:21160`, fornito dallo studente); la run non si è mai interrotta (uptime host 38 giorni).
- **Combo — TARGET SUPERATO all'update 17000**: val CE 3.007039 (≤ 3.0081612), t = 33309.5 s dall'avvio (`target.pt` salvato). Regola pre-registrata (≤ 17750 → positivo): **POSITIVO**. Confronto: H8+β2 da solo supera all'update 18000 (3.006213), ref mai. A 18000: combo 2.9906 vs H8+β2 3.0062 (−0.0156) vs ref 3.0148. Tempo ref all'update 18000: 35937 s → risparmio ≈ 2628 s (≈ 44 min, −7.3%) rispetto al punto di crossing di H8+β2 (stima: tempi del ramo H8+β2 approssimati con quelli della ref, stessa velocità). Singolo seed. In attesa della fine (18310).
- **Combo COMPLETA (status complete, 18310/18310)**: CE finale 2.9879 (ref 3.0103, H8+β2 3.0032 → −0.0223 / −0.0153); tempo totale 36106 s vs ref 36607 s (−501 s, ≈−1.4% pura velocità). Target a 17000 (33309.5 s). Archivio remoto `runs/combo_h8b2_h15_h16_results.tar.gz` (529,727 B) creato alle 20:48 UTC; download in attesa di permesso. AUTO_STOP (solo stop) atteso ≈30 min dopo la fine.
- **Download** (permesso dello studente): `runs/combo_h8b2_h15_h16_download/combo_h8b2_h15_h16_results.tar.gz`, sha256 22016491dc22af2de79c9650c9d225020fa805be79b95d9d5f83c5b99f1b03eb identico al remoto; estratto nella stessa cartella. Riga "Combo-3090" aggiunta al ledger di PROPOSAL.md e PROPOSAL_IT.md.

### 2026-12-09 — Piano pre-registrato: replica combo con seed 42 (non ancora lanciata)

- **Scopo**: verificare che il passaggio all'update 17.000 della combo (seed 1337) non dipenda dal seed. Il seed in `train.py` cambia sia l'inizializzazione dei pesi sia l'ordine di campionamento dei dati (`MemmapTokenLoader` con `args.seed + offset`).
- **Lanciatore**: `scripts/combo_seed42_3090.sh` (sha256 be069d71…19bd2). È identico a `combo_3090.sh` tranne `--seed 42`, l'output `runs/combo_h8b2_h15_h16_seed42`, il log `runs/combo_seed42_3090.log`, la combo seed 1337 aggiunta al riepilogo e un controllo finale che `args.seed` = 42 in `metrics.jsonl`. Codice invariato: model 4fcce233, train 20a61063, muon 5fc1d65e (gli stessi della run seed 1337).
- **Verifiche locali** (3070 Ti, 10 step): `args.seed` = 42 registrato e loss diverse da seed 1337 (9,3542 contro 9,3656); `bash -n` OK.
- **Budget**: ≈10,1 h di 3090 più ≈15 min di setup; `AUTO_STOP=1 AUTO_STOP_DELAY=1800` (solo stop, mai destroy).
- **Regola di decisione** (primo passaggio programmato sotto 3,0081612):
  - ≤ 17.500 → **replicata**;
  - 17.750 → **replicata** (stessa soglia di positività della run seed 1337);
  - 18.000 → **parzialmente replicata**: si riporta la media dei due seed, nessuna affermazione di guadagno su H8+β2;
  - ≥ 18.250 oppure nessun passaggio → **non replicata**: il risultato seed 1337 va riportato come dipendente dal seed.
- **Previsione**: passaggio tra 16.750 e 17.500 (centrale 17.000); CE finale 2,983–2,993. Il margine della combo seed 1337 sul target a fine run (−0,020) è circa 3 volte la dispersione tra seed vista in locale (0,006).
- **Arresti di sicurezza**: NaN, oppure CE più di 0,05 peggiore della combo seed 1337 per 2 validazioni consecutive prima dell'update 3000.
- **Limite noto**: la reference esiste solo con seed 1337, quindi il guadagno rispetto alla reference resta misurato su un solo seed della reference.

### 2026-12-09 — Lancio della replica seed 42

- **21:09 UTC**: l'istanza era ancora accesa. Lo script della combo seed 1337 era nel `sleep 1800` del suo AUTO_STOP: dopo circa 8 minuti avrebbe fermato l'istanza durante la nuova run. Ho annullato quello stop pendente (`kill -9` dello script 1443, poi del suo `sleep`; il job era già completo). Annotato in `runs/combo_3090.log`.
- Lanciatore caricato (sha256 be069d71… identico al locale); `check_starter` PASS; codice con gli stessi hash della run seed 1337; GPU libera.
- **Tentativi 1 (21:10:43) e 2 (21:14:26) persi prima dello step 1.** In entrambi il container si è riavviato circa 9 s dopo la chiamata di prova di AUTO_STOP (`vastai start instance` sull'istanza già accesa; CLI segnalata come deprecata). Stamattina la stessa chiamata non aveva causato riavvii. Le cartelle sono conservate in `runs/combo_h8b2_h15_h16_seed42_attempt{1,2}_container_restart`. Costo: circa 6 minuti di GPU, nessuno step di training.
- **Tentativo 3 (21:16:14 UTC)**: lanciato con `AUTO_STOP=0` (sessione tmux `seed42`), più un watcher separato solo-stop (`runs/seed42_stop_watcher.sh`, sessione tmux `seed42stop`). Il watcher attende la fine della sessione `seed42`, aspetta 1800 s e poi fa `vastai stop instance`: mai destroy, e nessuna chiamata di prova all'avvio.
- Verificato alle 21:24 UTC: step 70, 86,5k tok/s, 146.496.050 parametri. In `metrics.jsonl`: seed 42, normuon True, value_residual True. Container stabile (nessun riavvio). Fine prevista intorno alle 07:20 UTC (08:20 ora italiana); passaggio del target previsto verso le 06:35–06:45 UTC se avviene all'update 17.000.
- **Seed 42, 10% (22:20 UTC, step 1850)**: val 1750 s42 3.6083 vs s1337 3.6084 (−0.0001) vs ref 3.6369; differenze s42−s1337 entro ±0.006 da val 500; tempo 3635 s vs 3554 s (+81 s, ritardo costante dalla compilazione iniziale); mediana 87.4k tok/s.

### 2026-12-10 — Esito replica seed 42

- **COMPLETA** (07:30:38 UTC, code 0, seed check OK (42)). **Target superato all'update 16.750**: CE 3.008017 (margine 0.00015 sotto 3.0081612, molto stretto), t = 33469.4 s. CE finale 2.9840 (s1337 2.9879, H8+β2 3.0032, ref 3.0103).
- **Regola pre-registrata (≤ 17.500 → replicata): REPLICATA.** Due seed: passaggio a 17.000 (s1337) e 16.750 (s42); tempo al target 33310 s e 33469 s (media ≈ 33390 s ≈ 9 h 16 min), contro circa 35940 s per H8+β2 (stimato con la timing della ref): ≈ −42 min (−7%).
- Velocità: seed 42 più lenta del ≈2% nel finale (36844 s contro 36106 s totali; ritardo cresciuto da +80 s al 10% a +718 s a fine run; mediana finale 75.8k contro 77.1k tok/s) a parità di codice e macchina → ±2% è la variabilità di throughput tra run sulla stessa 3090. Al target la differenza è solo +159 s perché la s42 passa 250 update prima.
- **Bug del watcher di stop**: `tmux has-session -t seed42` corrisponde anche alla sessione `seed42stop` (match per prefisso), quindi il watcher non ha mai rilevato la fine. Alle 08:58 UTC l'istanza era ancora accesa e inattiva da circa 1,5 h. Nessun danno ai dati.
- Archivio remoto `runs/combo_h8b2_h15_h16_seed42_results.tar.gz` (529,899 B), non ancora scaricato.
- **Download** (permesso dello studente): `runs/combo_h8b2_h15_h16_seed42_download/`, sha256 25a777b0ec77e5d8219f802e8ee6c3fd5021146b35fc20365c596e779414d296 identico al remoto; estratto. Ledger di PROPOSAL.md e PROPOSAL_IT.md aggiornati (riga Combo-3090-s42: REPLICATA). L'istanza è ancora accesa: lo stop è in attesa di conferma.

### 2026-12-10 — Nuove ipotesi H18 e H10-combo: regole pre-registrate (scritte prima del lancio)

Punto di partenza: combo replicata (H8 + β2 0,999 + H15 + H16). Passaggi del target: update 17.000 (s1337) e 16.750 (s42); tempo al target 33.310 s e 33.469 s (media ≈33.390 s); CE finale 2,9879 e 2,9840. Le due nuove run cambiano **un solo fattore** rispetto alla combo, seed 1337, da zero, in sequenza con `scripts/next_3090.sh` (sha256 de895893b823…). Il codice ha gli stessi hash della combo (model 4fcce233, train 20a61063, muon 5fc1d65e).

**H18 — budget di token più corto (T = 16.000 update, 2.621.440.000 token, −12,6%).**
- Ipotesi: la combo supera il target quando l'LR è ancora al 15–17% del picco. Se l'annealing finisce prima, il calo finale della loss arriva prima.
- Cambia solo `DECAY_TOKENS=521502720`: lo stadio di cooldown dei dati dura 3.183 update invece di 5.493. Restano uguali stadio 1, mix boundary 9.155, inizio cooldown LR 9.155 e full-softmax 12.817.
- `--validate-data-only` sulla 3090 con questo budget: OK.
- Simulatore (`scripts/simulate_schedule.py`, fit sulla ref; euristica, non è una misura), applicato alle curve combo: CE finale 2,994–2,998, passaggio a 15.500–15.750.
- **Regola**: passaggio ≤ 15.750 → **positivo**; passaggio a 16.000 (validazione finale) → **positivo debole**, perché anticipa comunque di ≥ 750 update il miglior seed combo, cioè 3× la distanza tra i seed; non raggiunto → **negativo** (budget troppo corto).
- **Previsione**: passaggio a 15.750, tempo al target ≈ 30.600 s (≈ −45 min rispetto alla media combo).

**H10-combo — warmup della batch size sopra la combo, budget pieno.**
- Flag: `--batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant`. Pilot locali: −0,112 ± 0,003 su 2 seed a 840 update. Sulle run lunghe mi aspetto molto meno.
- **Regola**: passaggio ≤ 16.500 **e** tempo al target ≤ 32.400 s (≥ 990 s meglio della media combo, cioè oltre la variabilità di throughput del 2% ≈ 670 s) → **positivo**; passaggio a 16.750–17.000 → **neutro**; ≥ 17.250 → **negativo**. Riporto a parte il throughput durante la rampa (più step di ottimizzazione per token).
- **Previsione**: passaggio a 16.250–16.750; CE finale 2,980–2,986.

**Comune alle due run**
- Sicurezza: NaN, oppure CE più di 0,05 peggiore della combo s1337 per 2 validazioni consecutive prima dell'update 3000 → stop manuale.
- Budget: ≈ 8,9 h + ≈ 10,2 h ≈ 19 h di 3090. AUTO_STOP fa solo stop, senza chiamata di prova (bug del 2026-12-09).
- Watcher del 2026-12-09 (`seed42stop`, bug del match per prefisso): sessione tmux chiusa a mano il 2026-12-10, mai eseguito lo stop.
- **Smoke test locali** (3070 Ti, `local1h`): configurazione H18 (cooldown di 128 update invece di 252) OK. `total_steps` 716 e `decay_tokens` corretti in `metrics.jsonl`; cooldown LR anticipato all'update 421. Il test H10-combo è stato interrotto da un riavvio di WSL (exit 4, nessun output) ed è stato rilanciato.
- **Lancio NON avvenuto**: alle ≈ 09:25 UTC l'istanza 3090 rifiuta le connessioni SSH (`Connection refused`), anche se il sito Vast risponde. Probabilmente l'istanza è stata fermata, oppure ha cambiato indirizzo. `next_3090.sh` è già caricato sul disco dell'istanza (hash de895893b823) e la configurazione H18 è stata validata sui dati 3B. Serve il nuovo indirizzo SSH.
- **Smoke test H10-combo rilanciato: OK.** 110 update con combo + `--batch-ramp 8192000:4,16384000:2 --batch-ramp-lr constant`. Lo split ×4 e ×2 si attiva ai confini attesi (update 1–50 e 51–100); nessun NaN o errore; loss da 9,12 a 5,28. Throughput locale 35–38k tok/s, simile alla combo, anche se la 3070 Ti non misura bene il costo della rampa. Il codice di uscita 1 dello script veniva solo dall'ultimo `grep` per errori, che non ha trovato righe.

### 2026-12-14 — Analisi della proposta H19 (weight decay più alto su Muon). Niente lanciato.

- **Codice verificato.** Il decay è decoupled, `w ← w·(1 − lr·λ)` con l'LR corrente di Muon (`self._lr`), solo nel gruppo Muon; AdamW ha `weight_decay=0.0` (muon.py:131). Il percorso NorMuon usa lo stesso decay (muon.py:66–67), applicato prima di sommare l'aggiornamento. Il cautious decay è spento di default. Il resume rifiuta un λ diverso (train.py:1137). `muon_weight_rms` è già registrato in metrics.jsonl.
- **Conti ricalcolati.** TPP 20,478 → τ_opt 0,2208; τ attuale 0,6827; λ(τ_opt) 0,309. In locale: TPP 0,939 → τ_opt (estrapolato) 1,120; λ = 1,328 / 2,188 / 6,764 per τ = 1,12 / 0,68 / 0,22; τ(λ = 0,1) = 14,9.
- **Fonti (Power Lines v2, Sez. 2, E.3.1).** τ è calcolato con l'LR di picco; schedule lineare con warmup del 10% e decay a zero; solo AdamW; fit su TPP 20–1280 e modelli da 111M a 3,3B. **TPP < 1 non è nel fit.**
- **Schedule.** Nel nostro schedule Σ η_t = 0,748·η·S, contro ≈ 0,5·η·S nel paper. A parità di timescale integrato, sulla 3090 si avrebbe λ ≈ 0,21 invece di 0,31.
- **Combo s1337.** L'RMS dei pesi di Muon sale da 0,015 a 0,061 fino all'update ≈ 9.000, poi resta circa piatto (0,059 alla fine). Il timescale 1/(η·λ) = 12.500 update è più lungo della fase stabile (9.155 update).

### 2026-12-14 — H19 pilot locale: piano e regola pre-registrata (scritti prima del lancio)

- **Correzioni rispetto alla proposta iniziale**: aggiunto il braccio E (τ = 3,0) per coprire l'intervallo tra B e A; il controllo A va eseguito perché non esiste una run locale completa della combo; la regola sotto copre tutti i possibili vincitori.
- **Setup**: combo locale (`--decay-start-tokens 68812800 --cooldown-beta2 0.999 --value-residual --normuon`), seed 1337, `local1h` (840 update, 137.625.600 token), `--micro-batch 2 --grad-accum 40 --eval-interval 25`. Cambia solo `--weight-decay`. Hash del codice: model 4fcce233, train 20a61063, muon 5fc1d65e. Lanciatore `runs/local1h_h19/h19local.sh`. I log vengono copiati in `runs/local1h_h19/`; i `.pt` vengono cancellati.
- **Bracci** (τ = 1/(8e-4·λ·840)): A λ = 0,1 (τ 14,9, controllo); E λ = 0,496 (τ 3,0); B λ = 1,328 (τ 1,12, τ_opt estrapolato); C λ = 2,188 (τ 0,68, τ di oggi sulla 3090); D λ = 6,764 (τ 0,22).
- **Test**: `tests/test_weight_decay_groups.py` (2 test, con e senza NorMuon) verifica che λ cambi solo le matrici di Muon, con differenza esatta −lr·Δλ·w0, e che i parametri AdamW restino identici. Suite completa: 65 OK.
- **Regola** (CE finale all'update 840; rumore 0,006 = differenza tra seed della baseline locale):
  1. NaN, oppure norma del gradiente > 10× quella di A allo stesso step, in un braccio → quel valore è **negativo**.
  2. Vincitore in {E, B, C}, migliore di A di > 0,006, e D peggiore del vincitore di > 0,006 → **ottimo interno**: per Muon la forma "τ ottimo finito" regge. Si propone (senza lanciarla) una run sulla 3090 con λ tra 0,21 (correzione per lo schedule) e 0,31 (legge applicata alla lettera); la scelta finale spetta ad Alessandro.
  3. D migliore di tutti di > 0,006 → l'ottimo è sotto τ 0,22, fuori dalla previsione: legge non confermata per Muon. H19 diventa **"non verificabile in locale"** e decide Alessandro.
  4. A migliore, oppure tutti i bracci entro 0,006 da A → **nessun segnale** che più decay aiuti: H19 negativa in locale, nessuna run 3090 proposta.
  5. Primi due bracci entro 0,006 tra loro, con conseguenze diverse secondo i punti 2–4 → **replica seed 42** del migliore e di A prima di decidere.
- **Previsione**: ottimo interno tra B ed E (τ 1–3); D peggiore di 0,01–0,03; guadagno del migliore su A di 0,005–0,015, cioè al limite del rumore.
- **Durata stimata**: 5 × ≈ 72–78 min ≈ 6–6,5 h sulla 3070 Ti, a GPU libera.
- **Lancio H19 locale**: 2026-12-14 alle 22:28 (ora italiana), braccio A per primo. Hash verificati in WSL (4fcce233 / 20a61063 / 5fc1d65e). All'avvio: gruppo Muon con 87.736.320 parametri e decay = 0,1 con NorMuon; gruppo AdamW con 58.759.730 parametri e decay = 0,0; cooldown LR anticipato all'update 421. GPU libera (1,1 GB usati, 0%). Ordine dei bracci: A, B, C, D, E.
- **22:58 — su richiesta dello studente, stanotte girano solo A e B**; C, D ed E sono rinviati al 2026-12-15. Il loop già in corso non è stato toccato. Ho creato tre cartelle segnaposto (`runs/local1h_h19_{C,D,E}_*`, in WSL) che contengono `status = complete` e `POSTPONED.txt`, così `h19local.sh` le salta. **Non sono run**: vanno cancellate prima di eseguire i bracci rinviati. Fine prevista dopo B: circa 00:54.
- **Conseguenza per la regola**: con solo A e B non si applicano i punti 2–3, che richiedono D. Dopo stanotte si può dire solo se B migliora A di più di 0,006. La decisione si prende quando ci sono tutti i bracci.

### 2026-12-15 00:03 — H19 locale: A completo, B al 32%
- **Braccio A (λ 0.1, controllo)**: completo, 840/840 update in 4,254 s. CE finale **3.9245** (800: 3.9320; 825: 3.9259). Grad norm massimo 1.29. muon_weight_rms finale 0.0262.
- **Braccio B (λ 1.328)**: update 260/840 dopo 1,350 s. B−A alle stesse validazioni: 50 +0.008, 100 +0.003, 150 +0.011, 200 +0.023, 250 +0.027. muon_weight_rms a 270: 0.0178 (A 0.0209).
- Lettura provvisoria, **non una decisione**: B è dietro durante la fase stabile, come ci si aspetta da un decay più forte (pesi più piccoli). Conta solo la CE finale dopo il cooldown; la regola si applica a update 840. Fine prevista di B: circa 00:54.

### 2026-12-15 00:53 — H19 locale: B completo (A vs B)
- B (λ 1.328): 840/840 update, 4,367 s, exit 0, nessun NaN, grad norm massimo 1.286 (uguale ad A). muon_weight_rms finale 0.0190 (A 0.0262).
- Divario B−A durante la run:

  | Update | B−A |
  |---|---|
  | 300 | +0.035 (massimo) |
  | 400 | +0.026 |
  | 500 | +0.016 |
  | 600 | +0.013 |
  | 700 | +0.009 |
  | 800 | +0.001 |
  | 825 | −0.0002 |
  | 840 | −0.0007 |

- **CE finale: A 3.9245, B 3.9238 (B−A −0.0007), dentro il rumore di 0.006.**
- Lettura, non ancora decisione:
  - λ 13 volte più grande non migliora e non peggiora la CE finale su questo budget;
  - il cooldown cancella il ritardo della fase stabile, come previsto per un decay più forte;
  - nessuna instabilità.
- La regola pre-registrata richiede C, D ed E. Con solo A e B si può dire soltanto che B non batte A di più di 0.006.
- Il loop ha saltato C, D ed E tramite i segnaposto, come previsto. Cancellarli prima della run di domani.

### 2026-12-15 15:39 — H18 + H10-combo lanciati sulla 3090; C, D, E di H19 in locale
- **3090** (approvazione dello studente: "ho la 3090 … avvia i test"). Prima del lancio: GPU libera, nessun processo, hash di model/train/muon/train.sh/next_3090.sh identici al locale, dati verificati, limite 390 W come nelle run combo, 29 GB liberi.
- Avvio 14:39:40 UTC in tmux `next`, `AUTO_STOP=1 AUTO_STOP_DELAY=1800`: alla fine l'istanza viene fermata (non distrutta) dopo 30 minuti.
- Controllo H18: rispetto alla combo seed 1337 cambiano solo `decay_tokens` (900,000,000 → 521,502,720) e `out_dir`; total_steps 16,000. Loss uguali alla combo agli update 1–30 (differenza ≤1e-5). Throughput iniziale 87.9k tok/s contro 89.7k (−2%); primo update 313.7 s contro 288.7 s (compilazione).
- I messaggi "OutOfMemoryError: triton_mm" nel log sono configurazioni scartate dall'autotuning della compilazione, non memoria GPU esaurita.
- Regole di decisione: quelle del 2026-12-10, invariate.
- **Locale**: cancellati i tre segnaposto (contenevano solo POSTPONED.txt e status) e rilanciato h19local.sh alle 15:40; A e B saltati, C in corso, poi D ed E. Fine prevista circa 19:20.

### 2026-12-15 17:01 — ANOMALIA 3090: limite di potenza dimezzato durante H18; H19 braccio C completo
- **3090**: il limite di potenza è passato da 390 W (valore prima del lancio) a **195 W** a run avviata, fra gli update 50 e 100 (tra le 14:47 e le 14:52 UTC). Evidenze: `Current Power Limit 195 W`, `Default 390 W`, `SW Power Cap: Active`, clock circa 700–1000 MHz invece di 1860, temperatura 57 °C (nessun throttling termico attivo), nessun altro processo sulla GPU.
- Effetto: circa 42.5k tok/s contro 88.5k della combo agli stessi update. Update 1,220 in 4,858 s contro 2,560 s.
- La modifica non viene dai nostri script (nessuno imposta la potenza); probabile intervento dell'host, non verificato. Limite non toccato da noi (AGENTS.md).
- Correzione: il "−2%" annotato alle 15:39 valeva solo per i primi 30 update.
- Conseguenze: le loss restano confrontabili (update 1,220: 3.50975 contro 3.50982), quindi la regola di H18, basata sull'update di passaggio, resta applicabile. **I tempi di H18 non sono validi per la Track C.** La regola di H10 usa anche il tempo (≤32,400 s): a 195 W non è applicabile.
- **H19 C (λ 2.188)**: 840/840, 4,235 s, exit 0, grad norm max 1.29, **CE finale 3.9308** (A 3.9245, B 3.9238): peggio di A di 0.0063, appena oltre il rumore di 0.006. D in corso, poi E.

### 2026-12-15 — H10-combo rinviata, continua solo H18
- Scelta dello studente: "Solo H18, niente H10", per il limite di potenza a 195 W.
- Non ho modificato next_3090.sh mentre è in esecuzione. Ho creato sulla 3090 il segnaposto `runs/h10_combo_ramp/` (metrics.jsonl vuoto + POSTPONED.txt): lo script lo considera incompleto e salta H10. **Non è una run: va cancellato prima di eseguire H10.**
- Dopo H18 lo script termina e l'istanza viene fermata (non distrutta) dopo 30 minuti.

### 2026-12-15 17:27 — H18 al 10%, H19 D al 52%
- **H18**: update 1,620/16,000, 6,389 s. Validazioni allineate alla combo: 1,250 3.7231 (s1337 3.7236), 1,500 3.6582 (s1337 3.6587, s42 3.6610). Limite ancora 195 W, circa 43.5k tok/s. Fine stimata circa 08:35 del 2026-12-16.
- **H19 D (λ 6.764)**: update 440/840; a 400 CE 4.7825 contro 4.5582 di A (+0.224); grad norm max 1.43 (A 1.29, sotto la soglia di 10×). Lettura provvisoria: molto più indietro di B e C alla stessa altezza.

### 2026-12-15 19:01 — H18 al 20%, H19 D completo
- **H18**: update 3,220/16,000, 12,051 s. Validazioni allineate alla combo (3,000: 3.4520 contro 3.4518 s1337 e 3.4550 s42). Limite ancora 195 W, circa 43k tok/s. Fine stimata circa 08:25 del 2026-12-16.
- **H19 D (λ 6.764)**: 840/840, 4,340 s, grad norm max 2.50 (A 1.29; sotto la soglia di 10×). **CE finale 4.0515**, +0.127 rispetto ad A: nettamente peggio.
- **H19 E (λ 0.496)**: update 650/840, CE 4.0268 contro 4.0246 di A (+0.002). Fine prevista circa 19:17.

### 2026-12-15 19:19 — H19 locale: esito finale, NEGATIVA in locale

| Braccio | λ | CE finale | Rispetto ad A | RMS pesi Muon | Grad norm max |
|---|---|---|---|---|---|
| A | 0.1 | 3.92453 | — | 0.0262 | 1.29 |
| E | 0.496 | 3.92231 | −0.0022 | 0.0234 | 1.29 |
| B | 1.328 | 3.92382 | −0.0007 | 0.0190 | 1.29 |
| C | 2.188 | 3.93075 | +0.0062 | 0.0158 | 1.29 |
| D | 6.764 | 4.05147 | +0.1269 | 0.0091 | 2.50 |

- Tutti i bracci 840/840, exit 0, nessun NaN; un solo seed (1337).
- **Regola**: il punto 2 non si applica, perché il migliore (E) batte A di 0.0022 e servivano > 0.006. Non si applica il punto 3 (D è il peggiore). Nessuna replica dal punto 5: E, B e A sono entro 0.006, ma nessuno soddisfa il punto 2, quindi la conseguenza è la stessa.
- **Lacuna nella regola**: il testo del punto 4 ("A migliore, oppure tutti i bracci entro 0.006 da A") non copre alla lettera questo caso: il migliore è E, e C e D sono oltre 0.006 (in peggio). Applico il suo criterio, "nessun segnale che più decay aiuti": **negativa in locale, nessuna run 3090 proposta**. Lacuna riconosciuta dopo aver visto i risultati.
- **Previsione**: posizione del minimo corretta solo in parte (E, ma non distinguibile da A e B); guadagno previsto 0.005–0.015, misurato 0.0022; peggioramento di D previsto 0.01–0.03, misurato 0.127.
- **Limite**: TPP locale 0.94, fuori dall'intervallo della legge (20–1280). Il risultato non dice se λ 0.21–0.31 aiuterebbe sulla 3090 (TPP 20.5); dice solo che il pilot non dà motivo di spendere circa 10 ore.

### 2026-12-15 20:41 — H18 al 30%
- Update 4,820/16,000, 18,087 s, circa 43.3k tok/s, limite ancora 195 W. CE a 4,750: 3.3577 (s1337 3.3553, s42 3.3566); a 4,500: 3.3666 (3.3670, 3.3673). Nessuna anomalia. Inizio cooldown (9,155) previsto circa 01:15; fine circa 08:25 del 2026-12-16.

### 2026-12-16 14:56 — H18: esito non ancora letto; riepilogo per il team
- Il controllo automatico del 40% si è interrotto con exit 4 la sera del 15, senza stampare nulla (causa non accertata): nessun aggiornamento dopo il 30%.
- Alle 14:56 la 3090 rifiuta la connessione. È compatibile con lo stop automatico previsto dopo la fine di H18, ma non è verificato. **L'esito di H18 è sconosciuto** finché l'istanza non viene riaccesa e i log letti.
- Creato `proposal/ESPERIMENTI.html`, riepilogo degli esperimenti da condividere; CE e tempi ricontrollati sui metrics.jsonl locali.
