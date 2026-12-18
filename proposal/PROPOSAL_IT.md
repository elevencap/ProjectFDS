# Proposta di esperimento (BOZZA, non ancora approvata)

> **Traduzione italiana di `proposal/PROPOSAL.md`** (aggiornata al 2026-11-26). In caso di differenze vale la versione inglese, che resta quella di riferimento per la consegna. Quando si modifica una delle due, va aggiornata anche l'altra.

> Stato: bozza per la **Traccia C**, scritta il 2026-11-21 e aggiornata il 2026-11-23 con le ipotesi ordinate e le prime misure lato CPU.
> **Aggiornamento 2026-11-30:** sulla RTX 3090 la reference abbinata finisce a 3,010252 e **non raggiunge il target**. Il primo candidato che lo raggiunge è **H8 + β2** (cooldown dall'update 9.155 + β2 = 0,999 di AdamW nel cooldown): ramo da `mix_start.pt`, attraversamento all'update 18.000 (3,006213), finale 3,003175. Prossimo passo: la run di conferma ininterrotta da zero per il timer della Traccia C. Le ipotesi di sistema (H1–H3, H6) sono chiuse negative o messe in pausa; vedi le singole sezioni e il ledger.
> L'ipotesi principale (H1) è **provvisoria**: il pilot di profiling decide tra H1 e H2 (vedi "Regola di decisione"). La strumentazione dei tempi è implementata (`proposal/INSTRUMENTATION.md`).
> Le voci marcate **TBD** vanno decise o misurate prima delle run finali.

- **Team / autori:** TBD (3 membri)
- **Traccia principale:** C, raggiungere la CE di validazione della reference 3B (≤ 3.0081611946225166) in meno tempo reale su una RTX 3090 24 GB, partendo da inizializzazione casuale, entro il limite di 2.999.910.400 token.
- **Domanda di ricerca in una frase (provvisoria, H1):** Eliminare i graph break di `torch.compile` in ogni layer attorno all'operazione FlashAttention-2 con attention sink (e alla loss di Liger), così da poter attivare i CUDA graphs, riduce il tempo dall'avvio del processo al target della ricetta MiniPLE 3B su una RTX 3090, senza cambiare le loss di ogni update?
- **Ipotesi e meccanismo:** vedi "Ipotesi" più sotto (H1 principale, H2 alternativa, H3 secondaria). Principio comune: la ricetta usa già FA2, Liger, BF16, Muon compilato e `torch.compile`. Puntiamo quindi all'**overhead rimanente** (graph break, pause tra i lanci dei kernel, tempo di compilazione, scritture bloccanti dei checkpoint), preferendo modifiche che eseguono gli stessi kernel e quindi lasciano i numeri identici.
- **Metrica principale e criterio di successo esatto:**
  - Timer principale: tempo monotono trascorso dall'**avvio del processo di training** fino alla **validazione qualificante completata + checkpoint del target salvato**. Include import, setup di CUDA/modello/optimizer/loader, compilazione/autotuning, tutti gli update, attese sui dati, valutazioni programmate e scritture dei checkpoint.
  - Timer secondario: da subito prima del primo update allo stesso punto finale, per il confronto con il log storico.
  - Validazione qualificante: la prima validazione *programmata* (ogni 250 update, più quella finale) con CE sull'intero vocabolario ≤ 3.0081611946225166 sul set congelato da 128×2048. Riportiamo anche la valutazione precedente. Nessuna interpolazione.
  - Successo: tempo principale del candidato < tempo principale della reference abbinata, entrambi misurati sulla **stessa macchina noleggiata** con strumentazione e politica della cache del compilatore identiche, e il candidato raggiunge il target. Se una delle due run non raggiunge il target, viene riportata come "non raggiunto".
  - Riportati anche: token consumati all'attraversamento, throughput (token/s), picco di VRAM allocata/riservata, curve loss-tempo e loss-token.
- **Controllo e trattamento:**
  - Reference: la ricetta invariata (default di `scripts/train.sh`, seed 1337) più la *stessa* strumentazione di tempi e checkpoint del target del candidato, rieseguita sul nostro corpus ricostruito e sulla nostra macchina.
  - Candidato: la reference più esattamente una modifica di sistema (TBD).
  - Tenuti fissi: byte e ordine dei dati, tokenizer, modello (146.496.016 parametri) salvo modifiche architetturali, batch effettivo 163.840, schedule, protocollo di validazione, versioni del software, politica di potenza/clock della GPU, thread CPU, storage.
- **Ablazione (per H1):** registrazione delle custom op **senza** CUDA graphs (`max-autotune-no-cudagraphs`), contro CUDA graphs **senza** le custom op. Così si separa "un grafo intero permette a Inductor di fondere attraverso i vecchi break" da "i CUDA graphs eliminano le pause di lancio".
- **Parametri:** invariati (146.496.016 totali = addestrabili = distribuiti) per una modifica di sistema pura. Qualsiasi modifica architetturale deve restare tra 131.846.415 e 161.145.617 ed essere inventariata. Picco di VRAM: TBD dalla run di reference.
- **Seed / checkpoint di partenza:** inizializzazione casuale, seed 1337. Nessun checkpoint preaddestrato.
- **Dati:** ricostruzione di default con `prepare_data.py`, sorgenti fissate, tokenizer e validazione congelati. Gli stessi byte preparati sono usati per entrambe le run. Il tempo di preparazione dei dati è riportato a parte ed escluso da entrambi i timer.
- **Budget di token / griglia di valutazione / schedule:** limite di 2.999.910.400 token (18.310 update da 163.840). Validazione ogni 250 update. Schedule WSD di default, salvo che il candidato lo cambi deliberatamente, cosa che va dichiarata.

## Fatti del materiale del corso che condizionano questa traccia

- **La reference raggiunge il target solo alla sua ultimissima valutazione.** In `baselines/3b/metrics.jsonl` la CE è 3.00845 all'update 18.250 (ancora sopra il target) e 3.00816 all'update 18.310 (finale). Per una ricetta invariata, il tempo al target è quindi in pratica **l'intera run**.
- **Una modifica di sistema pura che conserva la matematica** (stesso ordine dei dati, stessi update) dovrebbe produrre la stessa curva di loss e raggiungere il target allo stesso step finale in meno tempo. È l'affermazione più pulita per la Traccia C.
- **Rischio: sul corpus ricostruito la reference stessa potrebbe finire leggermente sopra 3.00816.** Il corpus differisce dalle porzioni storiche e il margine finale è minuscolo. Se la reference abbinata manca il target, dobbiamo riportare "non raggiunto" e non possiamo allentare il target. → **Eseguire prima la reference**; se lo manca, chiedere al docente prima di spendere altro budget.
- Throughput storico: circa 77.000 token/s (log a metà run), cioè ~11 h per run. Tempo registrato: 39.633 s fino alla validazione finale (da `time_unix`, escluso il setup).
- L'esecuzione attuale usa già BF16, FlashAttention 2, loss Liger, `torch.compile` (`max-autotune-no-cudagraphs`) e Muon con Newton-Schulz compilato. I guadagni facili potrebbero essere già stati presi.
- Salvataggi durante una run: `latest.pt` ogni 1.000 update (~1,4 GB ciascuno), più `mix_start.pt`, `stage1_end.pt` e `final_l3_mix.pt`. Il tempo di scrittura conta nel timer principale.
- **Il margine sul target è minuscolo:** la reference finisce esattamente a 3.00816. Qualsiasi modifica che altera i calcoli numerici (kernel diversi, ordine di riduzione diverso) può spostare la CE finale più di quel margine. Preferiamo modifiche che eseguono gli stessi kernel, e verifichiamo l'uguaglianza delle loss update per update nel test di equivalenza.

## Misure fatte finora (CPU / log storico / GPU locale; non risultati sulla 3090)

| # | Misura | Risultato | Conseguenza |
|---|---|---|---|
| M1 | `CandidateBuilder.build` su token di validazione reali, target 20×2048, CPU locale, mediana di 25 | **≈0,2 ms** per microbatch (P = 10.240 e 14.336); copia del chunk da memmap ≈0,01 ms | Trascurabile rispetto a ~0,5 s di lavoro GPU per microbatch → la costruzione dei candidati su CPU è **scartata** come collo di bottiglia |
| M2 | Throughput storico per blocchi di 1.000 update (`baselines/3b/metrics.jsonl`) | ~84,6k tok/s fino all'update ~7.000, poi ~79–80k **ancora in puro L2**; ~74,7k nella miscela 75/12,5/12,5; ~70k nel cooldown con vocabolario completo | Il primo calo **non** è causato dal cambio di miscela (update 9.155): probabilmente un fattore della macchina (clock/temperatura/altro carico), non registrato storicamente → registrare `nvidia-smi dmon`, usare la stessa macchina. Il rallentamento nel cooldown corrisponde alla testa della loss più grande. |
| M3 | Picchi di ricompilazione storici | finestre a ~9–10k tok/s agli update 10.440 e 12.820 | Le ricompilazioni ai cambi di forma della loss costano secondi, non minuti |
| M4 | Stima a mano dei FLOP per token (forward) | layer lineari ≈171 MFLOP, attenzione ≈15 MFLOP (4 layer globali + 14 locali), testa della loss ≈13 MFLOP campionata / ≈42 MFLOP completa | Attenzione ≈7–8% del calcolo, già FA2 → le idee sui kernel di attenzione hanno un tetto (Amdahl); Muon ≈1% |
| M5 | CE di validazione storica durante il cooldown lineare | 3,1866 (update 12.750), 3,1068 (15.000; LR 0,60), 3,0398 (17.000; LR 0,24), 3,0125 (18.000; LR 0,06), 3,0082 (18.310; LR 0) | La loss scende costantemente insieme al LR, come riportano Hägele et al. Il target viene attraversato solo all'ultima valutazione, quindi un calo anticipato del LR potrebbe anticipare l'attraversamento (H4). |
| M6 | Stima a mano dei FLOP/s del modello ottenuti (numeratore della MFU stile PaLM) | training ≈ 3 × 199 ≈ 600 MFLOP/token nella fase campionata; ai ~84,7k tok/s storici ≈ **51 TFLOP/s** ottenuti | Forse una MFU già alta, quindi i guadagni di tipo overhead (H1) potrebbero avere poco margine. MFU = ottenuti ÷ picco BF16 denso di una RTX 3090 (TBD dal whitepaper GA102 di NVIDIA). Il log storico registra solo l'UUID della GPU, non il modello, quindi la MFU storica non è confermata; va ricalcolata sulla nostra 3090 dalla run di reference (D1). |
| M7 | **Pilot di sviluppo locale, RTX 3070 Ti 8 GB, WSL2 — non è un'evidenza sulla 3090** (2026-11-25; `runs/pilot_local_3070ti_b`). Ricetta invariata tranne micro-batch 2 × accumulo 40 (stessi 163.840 token/update), un sottoinsieme ricostruito di ~65M token, 120 update, validazione ogni 50, target di prova largo CE ≤ 8 | Lo SHA256 della validazione ricostruita coincide con la reference congelata. **Graph break:** uno, alla loss Liger (`model.py:454`, il `torch.compiler.disable` voluto); nessuno attorno alla funzione autograd FA2-sink. **Ricompilazioni:** 8 varianti compilate di `update_bucket` di Muon (una per gruppo di forme; entro il limite di Dynamo), nessuna ricompilazione del modello. Avvio → primo update ≈105 s (cache vuota, compilazione inclusa). A regime ≈38,7k tok/s, ≈4,2 s/update: forward ≈1,45 s, backward ≈2,68 s, optimizer ≈0,05 s, dati + candidati ≈0,04 s (i timer di fase aggiungono sincronizzazioni). Profiler (update 61–70): `aten::mm` ≈64% del tempo CUDA, FlashAttention fwd+bwd ≈11%. Validazione (128 sequenze) ≈4,6 s; salvataggio checkpoint 1,4–1,8 s (1,4 GB, disco locale); picco 3,9 GiB allocati | Tutti i percorsi CUDA della strumentazione funzionano: `target.pt` al primo attraversamento (non sovrascritto dopo), entrambi i timer, `latest.pt`, `--stop-after-steps`, profiler, timer di fase, `nvidia-smi dmon`. Il tempo GPU è dominato dalle moltiplicazioni di matrici e non ci sono graph break dentro i layer, quindi **la premessa di H1 è indebolita** (da confermare sulla 3090 con micro-batch 20). La compilazione ≈100 s è ≈0,25% di una run da 11 h, quindi **H2 sembra piccola** (da rimisurare). Optimizer/dati/candidati ≈2%: conferma M1 e lo scarto di Muon. Una finestra del profiler di 10 update ha scritto una trace di ~1 GB e costato ≈2,5 min → usare una finestra di 3 update sulla 3090. Problema solo di WSL: il PATH di Windows ereditato faceva sollevare PermissionError alla chiamata informativa `nvcc --version` di Inductor; risolto con un PATH solo Linux nello script di lancio locale, senza modifiche alla repo. |

## Ipotesi (in ordine; decide il pilot)

**H1 (principale, provvisoria): graph break + CUDA graphs.**
- *Meccanismo:* `attention_sinks.py` incapsula le operazioni interne di forward/backward di FlashAttention-2 (con il log-sum-exp `lse`) in una `torch.autograd.Function` personalizzata, e la loss Liger è sotto `@torch.compiler.disable`. Probabilmente Dynamo non riesce a tracciare nessuna delle due, quindi il grafo si spezza verosimilmente in ognuno dei 18 layer. Registrarle come `torch.library.custom_op` (con un'implementazione fake/meta e una registrazione autograd) dà a Inductor un grafo unico e rende utili i CUDA graphs (`--compile-mode max-autotune`).
- *Previsione:* meno graph break (`TORCH_LOGS=graph_breaks`), meno pause della GPU nella trace, qualche % in più di token/s, loss identiche update per update.
- *Rifiutata se:* il pilot mostra pochi graph break o nessuna pausa della GPU, oppure il guadagno end-to-end è sotto il rumore tra run (~1%), oppure le loss differiscono.
- *Aspettativa ridotta (dalle letture):* il blog di PyTorch "Accelerating PyTorch with CUDA Graphs" riporta grandi guadagni quando il lavoro è limitato dalla CPU (batch piccoli, molti kernel brevi; Mask R-CNN con 1 immagine per GPU ×1,70) e guadagni piccoli a batch grande (BERT ×1,12). Il nostro microbatch è grande (20×2048 = 40.960 token), e M6 suggerisce che la GPU possa essere già ben sfruttata. H1 resta quindi principale solo se il pilot mostra pause reali della GPU.
- *Evidenza dal pilot locale (M7, 3070 Ti, non 3090):* Dynamo **non** ha segnalato graph break attorno alla funzione FA2-sink, solo quello voluto alla loss Liger, e le moltiplicazioni di matrici occupano ≈64% del tempo CUDA. La parte del meccanismo "graph break in ognuno dei 18 layer" quindi non si osserva. Restano il break di Liger e possibili pause di lancio, da verificare sulla 3090 con micro-batch 20. H1 non è più l'esperimento principale atteso; lo è H4.

**H2 (alternativa): costo di compilazione/autotuning rispetto al tempo di esecuzione.**
- *Meccanismo:* `max-autotune` prova varianti dei kernel al primo uso, e questo conta nel timer della Traccia C. Se il tempo di compilazione in più supera quanto fa risparmiare in ~11 h, la modalità `default` raggiunge il target prima.
- *Misura:* `setup_seconds`, tempo ai primi update, token/s a regime in entrambe le modalità.
- *Rischio:* kernel diversi cambiano i calcoli numerici, quindi la run potrebbe mancare il minuscolo margine sul target. L'autotuning stesso può scegliere kernel diversi tra una run e l'altra, cosa che tocca anche il controllo.

**H3 (secondaria): scrittura asincrona dei checkpoint.** Il progetto segue CheckFreq (Mohan, Phanishayee, Chidambaram, USENIX FAST 2021): uno snapshot → persistenza in due fasi, con la persistenza in parallelo al training e un overhead contenuto entro il 3,5% secondo il loro abstract. Era leggibile solo l'abstract, quindi i dettagli vanno letti nel PDF prima di implementare. Si copia lo stato in memoria host e si scrive `latest.pt` in un thread in background, tenendo le scritture fuori dal percorso critico. Il guadagno atteso è piccolo (≈22 salvataggi bloccanti; ~1,2 s ciascuno in un test locale su CPU, probabilmente di più su storage noleggiato). I numeri restano identici. Ragionevole come seconda modifica, difficilmente un risultato da sola.

**H4 (indipendente da H1–H3): forma del cooldown (convergenza, non sistemi).**
- *Risultato (RTX 3090, 2026-11-29; log in `runs/3090_h4/`):* **nessun ramo attraversa il target, e nemmeno la reference abbinata.**
  - CE di validazione finale: reference (lineare) **3,010252**, 1−√ **3,009424** (−0,0008), 1−square **3,016113** (+0,0059); target 3,0081611946 → tutte e tre "non raggiunto".
  - 1−√ è molto avanti durante il cooldown (−0,031 a 15.000; −0,015 a 17.000), ma il distacco si chiude a −0,0008 alla fine: dentro il rumore plausibile tra run (in locale la differenza tra seed era 0,006; sulla 3090 non è misurata).
  - 1−square perde, al contrario dell'ordine locale, come prevede la spiegazione di Dremov et al. sul regime.
  - La reference segue la curva storica entro ±0,005 in tutte le valutazioni controllate e finisce +0,0021 sopra (corpus ricostruito, PROTOCOL :64).
  - Esito della regola di decisione: **H4 da sola è negativa per Track C** (nessun attraversamento anticipato); 1−√ è la forma migliore per qualunque run che si ferma prima della fine del cooldown.
- *Stato prima della run (2026-11-28, corretto):* **mantenuta, da provare sulla 3090 a noleggio.**
  - Una nota precedente in questo file la segnava come scartata: era un malinteso. Per il team H4 era solo *non verificabile sulla 3070 Ti* (regime locale ≈0,7 token/parametro contro ≈14 sulla 3090).
  - Piano: quando la run di reference scrive `stage1_end.pt`, si fanno i rami di solo cooldown `1-sqrt` e `1-square` (opzionale `linear-0.7`).
  - Il braccio lineare è la reference stessa: il rumore del resume misurato in locale è ≤1e-4.
  - Script: `scripts/h4_3090.sh`.
- *Fonte:* Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", arXiv:2405.18392 **v3** (NeurIPS 2024 spotlight), Sez. 3.2, App. B.1 (Fig. 16–18), Sez. 5.
  - Il loro risultato: con LR costante seguito da un cooldown, la forma f = 1 − √x batte costantemente il decadimento lineare a parità di lunghezza del cooldown. Vale anche con un altro LR e con un cooldown del 10% invece del 20%. Il calo della loss segue la curva del LR.
  - La loro scala è vicina alla nostra (ablazioni a 124M–210M su ~6B token; noi addestriamo 146M su 3B token, ~20 token/parametro).
  - Differenze che per noi la rendono solo un'ipotesi: AdamW contro il nostro Muon + AdamW; contesto 512 contro 2048; il loro cooldown non coincide con un cambio di miscela dei dati e di softmax completo; non riportano un divario numerico tra le forme.
- *Modifica:* `--decay-shape 1-sqrt` (default `linear`). Il cooldown mantiene inizio (update 12.817) e lunghezza (5.493 update), quindi i confini della miscela e del softmax completo non si spostano. I LR di picco sono invariati.
- *Previsione:* la CE di validazione scende prima nel cooldown. Il target 3.0081611946 viene attraversato a una **validazione programmata precedente** rispetto alla reference (che lo attraversa solo all'update 18.310). Con `--stop-at-target` la run finisce prima. La CE finale è più bassa, il che dà margine sul target.
- *Rifiutata se:* il ramo 1−√ non attraversa il target a una validazione programmata precedente rispetto alla reference lineare abbinata, oppure la sua CE finale non è più bassa.
- *Ablazione del meccanismo:* `--decay-shape 1-square`, che tiene il LR alto più a lungo. Se il meccanismo ("la loss segue il LR, quindi un calo anticipato del LR dà un calo anticipato della loss") è giusto, deve attraversare dopo il lineare, o non attraversare affatto.
- *Evidenza locale (run di sviluppo sulla 3070 Ti, 2026-11-27; non è evidenza sulla 3090; vedi ledger e `proposal/DIARIO.md`):*
  - Il regime è minuscolo e molto poco allenato: lo stage 1 è di 96M token per 146M parametri (≈0,7 token/parametro), con CE finale ≈3,9.
  - 1−√ **perde** contro il lineare di +0,0370 ± 0,0009 di CE di validazione finale su 3 seed (1337, 42, 2024).
  - Con un seed ciascuna: `1-square` **vince** di −0,0242; la nuova `linear-0.7` (lineare abbassato, Dremov et al. 2025, arXiv:2508.01483v1) perde di +0,0317.
  - L'ordine è monotono rispetto a quanto a lungo il LR resta alto. Combacia con la spiegazione bias-varianza di Dremov et al. (lontano dalla soluzione, esplorare batte sfruttare), non con il meccanismo "calo anticipato del LR → calo anticipato della loss" scritto sopra.
  - Questo **non** decide H4 sulla 3090, dove lo stage 1 è ≈14 token/parametro, vicino ai ≈13 dei paper. I rami previsti sulla 3090 devono quindi confrontare `linear`, `1-sqrt` **e** `1-square` dal vero `stage1_end.pt`.
- *Progetto economico (idea della Sez. 5 del paper stesso):* la run di reference scrive `stage1_end.pt` all'inizio del cooldown. Da lì si riprendono rami di solo cooldown in cartelle nuove (`--resume runs/<ref>/stage1_end.pt`, con `EXTRA_TRAIN_ARGS="--decay-shape 1-sqrt"` e poi `1-square`). Hanno lo stesso ordine dei dati, stato del loader/RNG e pesi; cambia solo la forma del LR. Ogni ramo è ~5.493 update (≈3,5 h ai ~70k tok/s storici).
  - Il codice permette di cambiare forma **solo** riprendendo esattamente all'inizio del cooldown, e lo rifiuta altrove.
  - Il confronto tra rami è un'evidenza sulla convergenza. **Non** è un risultato di tempo per la Traccia C, perché il timer principale richiede un unico processo dall'avvio. Se 1−√ attraversa prima, una run completa ininterrotta da zero con `--decay-shape 1-sqrt` fornisce l'affermazione sul tempo.
  - La velocità per update è invariata, quindi H4 si può combinare in seguito con H1. Quella combinazione richiede una run propria ed etichettata; ogni effetto va prima mostrato da solo.
- *Entità attesa:* sconosciuta, perché il paper non dà numeri. Ogni validazione programmata di anticipo risparmia 250 update ≈ 10 min ≈ 1,5% della run. Il risultato è significativo solo se l'attraversamento si sposta di diverse valutazioni, e deve superare la variazione tra run. Un risultato con un solo seed è etichettato come preliminare.

**H6 (candidata, decisa da un microbenchmark): il backend di loss esistente più veloce.**
- *Fonte:* Wijmans et al., "Cut Your Losses in Large-Vocabulary Language Models", arXiv:2411.09009 v2 (ICLR 2025 oral), Tabella 1. Su una A100 con vocabolario da 256k, loss + gradiente richiedevano 145 ms (CCE), 143 ms (`torch.compile`) e 304 ms (Liger), quindi Liger non è sempre il più veloce. Il paper riporta anche che il vantaggio di velocità di CCE si riduce per vocabolari piccoli (~32k), e che il pretraining richiede la sua variante con sommatoria di Kahan.
- *Modifica:* nessun nuovo codice o dipendenza. `model.py` ha già `--loss-backend liger | torch | chunked`. Microbenchmark dei tre sulla 3090 con le nostre forme: 40.960 righe × d = 640; P = 10.240, 14.336 e il completo 32.768; forward + backward; sincronizzato, con riscaldamento, ripetuto.
- *Entità attesa:* limitata dalla quota di calcolo della testa: ≈6,5% nella fase campionata e ≈18% nel cooldown con vocabolario completo (30% dei token).
- *Via libera / stop:* un backend chiaramente più veloce (oltre il rumore del microbenchmark) nella fase in cui sarebbe usato diventa H6, con un controllo di equivalenza delle loss update per update. Kernel diversi possono cambiare i calcoli numerici, quindi vale il minuscolo margine sul target, come per H2. CCE in sé **non** è prevista: aggiunge una dipendenza, che richiede una motivazione misurata (AGENTS.md).
- *Risultato del microbenchmark (2026-11-28, RTX 3070 Ti, stessa architettura Ampere sm_86 della 3090; `scripts/bench_loss.py`, `runs/bench_loss/`):*
  - `torch` non è disponibile in torch 2.8 (manca `F.linear_cross_entropy`).
  - Alla **forma della 3090** (40.960 righe) Liger è il più veloce del 26–43%: mediana forward + backward 47,3 / 59,5 / 159,4 ms per P = 10.240 / 14.336 / completo, contro 63,9 / 85,2 / 216,0 ms del miglior chunked compilato → **stop per la run sulla 3090: si tiene `liger`**.
  - Avvertenza: sulla 3070 Ti Inductor segnala "Not enough SMs to use max_autotune_gemm mode", quindi va confermato con una ripetizione di 5 minuti sulla 3090.
  - Alla **forma locale** (4.096 righe) vince il chunked-8192 compilato (19,7 contro 32,2 ms con il vocabolario completo). Nel training locale ha dato +0,5% di tok/s nella fase stabile campionata (livello del rumore) e **+14,6%** nel cooldown con vocabolario completo (mediana 33,2k contro 29,0k tok/s), con train loss entro 1e-4 e senza il graph break di Liger.
  - È un risultato solo per la forma locale (vedi ledger): utile per run di sviluppo più veloci del team, non per la 3090.

**Diagnostiche (non ipotesi; rafforzano qualsiasi risultato):**
- **D1, MFU** (PaLM, Chowdhery et al., arXiv:2204.02311 v5, Sez. 4.1, App. B). MFU = token/s osservati ÷ token/s al picco di FLOP/s, con FLOP del modello per token = 6N + 12·L·H·Q·T, senza contare la ricomputazione. Per MiniPLE: usare il contesto di attenzione effettivo (256 per i layer locali, media causale per quelli globali) e contare esplicitamente la testa della loss campionata o completa. Riportare la MFU di reference e candidato in ogni fase.
- **D2, gradient noise scale** (McCandlish et al., arXiv:1812.06162, App. A.1; formule da verificare nel PDF). Ogni update accumula già 4 microbatch, quindi sono disponibili le norme del gradiente a due dimensioni di batch (microbatch e update). Danno B_simple quasi gratis. Opzionale, e solo agli step di log, per giustificare il mantenimento del batch.

**Scartate o messe in secondo piano, con motivazione:**
- Costruzione dei candidati su CPU (M1).
- Nuovi kernel di attenzione: attenzione ≈7–8% del calcolo e già FA2; FlashAttention-3 richiede Hopper (M4).
- Ottimizzazioni di Muon: ≈1% del calcolo, già compilato e raggruppato per forma.
- Softmax campionato più lungo nel cooldown: cambia l'obiettivo e la convergenza, con un margine di 0,0003.
- Cambi della geometria del microbatch (cambia l'ordine dei dati).
- **Batch effettivo più grande:** su una GPU il tempo scala con i token, non con gli step.
  - McCandlish et al. (arXiv:1812.06162) mostrano che sotto la dimensione critica del batch i batch più grandi risparmiano step, non dati. Zhang et al. ("How Does Critical Batch Size Scale in Pre-training?", arXiv:2410.21676 v4, ICLR 2025) trovano che scala soprattutto con la quantità di dati; la loro stima per 151M è ~0,5M token a contesto 512 (da un riassunto, da verificare).
  - Il nostro batch da 163.840 token è probabilmente sotto, quindi un batch più grande non darebbe guadagno di tempo e cambierebbe l'ordine dei dati.
- **Sequence-length warmup** (Li, Zhang & He, arXiv:2108.06084 v4, NeurIPS 2022):
  - I loro guadagni (fino a 2,2× in token / 3,7× in tempo a 117M) vengono soprattutto dalla stabilità con batch grandi (512–4K sequenze) e LR aggressivi.
  - In MiniPLE il calcolo per token dipende poco dalla lunghezza (attenzione ≈7–8%, M4), il batch è piccolo e il troncamento butta via token. Ogni nuova lunghezza causerebbe una ricompilazione (`dynamic=False`), e cambia la presentazione dei dati.
- **Multi-token prediction:**
  - Soft-MTP ("Multi-Token Prediction Done Right", arXiv:2610.38331 v1, Tabella 3): a 167M, la perplessità next-token su FineWeb-Edu è 15,952 contro 15,230 del training next-token semplice, cioè peggiore a tutte le dimensioni mostrate. Aggiunge ≈26% di FLOP di matmul per token e ≈21% di throughput in meno (Tabella 5, 1,2B, H200).
  - Gloeckle et al. (arXiv:2404.19737): i modelli piccoli sono "peggiori della baseline" (Fig. 3; Tabella S7, 0,3B), con un overhead di training del 7–22% alle dimensioni piccole (Tabella S5).
  - Il nostro target è la CE next-token, quindi la MTP va contro di esso.

**H7 + H8 (nuove, 2026-11-30): abbassare la CE FINALE per raggiungere il target.**
La reference sulla 3090 finisce a 3,0103, 0,0021 sopra il target ("non raggiunto"). Un candidato per la Traccia C deve quindi avere una CE finale più bassa, non solo più token/s. Due leve sullo schedule, entrambe ammesse come modifiche controllate dello schedule di LR/batch (PROTOCOL :62), con numero di token, ordine dei dati e confini del mix invariati:

- **H7, batch che cresce (update iniziali).**
  - *Fonti:*
    - Merrill et al., "Critical Batch Size Revisited", arXiv:2505.23971v3, Sez. 3.3 e 4.1-4.3, Tab. 1. Il batch critico parte da quasi zero e cresce durante il training. Su OLMo 1B, con il batch che cresce la loss dopo l'anneal è 0,0053 più bassa del controllo a batch piccolo (una run per configurazione).
    - Fazla et al., arXiv:2610.02355v1, Tab. 1. Un batch che cresce con la distanza dall'inizializzazione batte i batch fissi piccoli e grandi a parità di token, su OLMo2 100M-1B a ≈20 token/parametro, con 3 seed. Letto in parte da un riassunto.
  - *Modifica:* `--batch-ramp TOKENS:SPLIT,...` (già implementato, spento di default). I primi update programmati si dividono in più update dell'ottimizzatore; il micro-batch 20 resta, quindi i token/s dovrebbero cambiare poco.
  - *Evidenza locale (un seed, 3070 Ti, ≈0,7 token/parametro):* con la rampa a LR costante la CE finale scende di 0,109, con la regola 1/√ di 0,044 (differenza tra i seed della baseline 0,006). Il vantaggio si riduce molto con la lunghezza del training, e a 14 token/parametro potrebbe sparire.
  - *Previsione (3090):* CE finale almeno 0,002 sotto la reference e un attraversamento a una validazione programmata precedente.
  - *Scelta ancora aperta:* lunghezza della rampa in token assoluti (il batch critico cresce con i dati visti, Merrill et al.) oppure in proporzione alla run.
- **H8, cooldown più lungo (il LR inizia a scendere prima), scelto con un simulatore basato sulla teoria convessa.**
  - *Fonti:*
    - Schaipp et al., arXiv:2501.18965v2, Teor. 3.1, Eq. (7)-(8): bound sull'ultima iterata di SGD in funzione dello schedule di LR, che riproduce il calo della loss nel cooldown WSD.
    - Hägele et al. 2024: cooldown più lunghi aiutano.
  - *Simulatore:* `scripts/simulate_schedule.py` adatta CE ≈ c0 + c1·f1 + c2·f2 (f1 e f2 vengono dal bound, c ≥ 0) **solo sul cooldown della reference** (23 validazioni, RMSE 0,0015), poi prevede gli altri schedule.
  - *Verifica fuori campione, su run che il modello non ha mai visto (i rami H4).* Δ rispetto alla reference, previsto contro misurato:

    | Ramo | A metà cooldown | Finale |
    |---|---|---|
    | 1−√ | −0,0345 contro −0,0333 (update 15.000) | −0,0020 contro −0,0008 |
    | 1−square | +0,0373 contro +0,0346 (update 16.000) | +0,0061 contro +0,0059 |

    Ordine e grandezza sono giusti, ma il simulatore sopravvaluta i guadagni di ≈0,001-0,003. Un adattamento su tutta la run (dall'update 1.000) va male (RMSE 0,041) e non si usa.
  - *Previsioni (euristiche, errore ≈±0,003):*
    - Cooldown lineare che parte all'update 9.155, a metà run: lì c'è già il confine del mix di dati e c'è `mix_start.pt`. CE finale ≈3,0063 (−0,0040 rispetto alla reference); il target verrebbe attraversato all'update 18.000 invece che mai.
    - Inizio tra 7.000 e 10.000: tra −0,0034 e −0,0040. Inizio a 12.000: solo −0,0015 (non raggiunto).
    - Decadimento lineare su tutta la run: peggio (+0,0114, con il LR di picco fisso).
    - I budget totali più corti **non** sono affidabili: un adattamento sul solo cooldown non riesce a stimare il termine dei token.
  - *Test:* un ramo sulla 3090 da `mix_start.pt` della reference (update 9.155, ancora sul disco dell'istanza Vast ferma), con il LR che scende linearmente da lì; confini del mix di dati e del softmax completo invariati. Sono ≈9.155 update, cioè ≈5 h e ≈1,2 $. Implementato il 2026-11-30: `--decay-start-tokens` (default 0 = ricetta; sposta solo il LR, i confini di dati e softmax restano fermi; un inizio diverso può solo ramificare esattamente dal nuovo inizio, mai dopo), 2 nuovi test unitari, script di lancio `scripts/h8_3090.sh` (con `AUTO_STOP=1`).
  - *Regola di decisione (fissata ora):*
    - CE finale del ramo ≤ target e almeno 0,002 sotto la reference → run di conferma ininterrotta per il timer della Traccia C (≈10 h), poi combinazione con H7 in una run etichettata a parte;
    - ramo entro ±0,001 dalla reference → H8 negativa, e il simulatore era troppo ottimista;
    - in ogni caso il ramo misurato serve a ricontrollare il simulatore.
  - *Risultato (RTX 3090, 2026-11-30; log in `runs/3090_h8/`):* ramo da `mix_start.pt`, con il LR che scende linearmente dall'update 9.155.
    - CE di validazione finale **3,008566** contro 3,010252 della reference (**−0,0017**); target 3,0081612 → **non raggiunto, per 0,0004**.
    - Avanti rispetto alla reference in tutte le valutazioni (massimo −0,051 a 13.000).
    - Token/s invariati: decay-l3_mix_75 85.009 contro 86.127 della fase stabile; cooldown 76.205 contro 76.805.
    - *Regola di decisione:* non si applica nessuno dei due casi (non è almeno 0,002 sotto, non è entro ±0,001): **non conclusiva, parzialmente positiva**. Niente run di conferma con H8 da sola, perché non raggiunge il target.
    - *Ricontrollo del simulatore:* l'adattamento sul cooldown della reference ha previsto bene la forma della curva H8 (−0,0113 contro −0,0115 misurato a 10.000), ma ha sopravvalutato il guadagno finale (−0,0040 contro −0,0017).
      - Sui tre rami i guadagni finali sono sopravvalutati di un fattore ~2–2,5 (1−√ −0,0020 contro −0,0008; H8 −0,0040 contro −0,0017), mentre le perdite sono previste bene (1−square +0,0061 contro +0,0059).
      - Un adattamento congiunto sulle quattro run, comprese le fasi di dati prima del cooldown, fallisce (RMSE 0,008, segno sbagliato per H8) e viene scartato.
  - *Rischi:* la teoria è per SGD convesso, mentre noi usiamo Muon + AdamW e un cambio di mix di dati; inoltre il guadagno è della stessa grandezza del rumore plausibile tra seed sulla 3090, che non è ancora misurato.
- **H8 + β2 di AdamW più alto nel cooldown (pianificata il 2026-11-30).**
  - *Fonte:* Dremov, Hägele, Kosson & Jaggi, arXiv:2508.01483v1 (TMLR 2025), Sez. 6.2, Fig. 11 (letta nel sorgente TeX).
    - Con il cooldown sqrt e β di base (0,9, 0,95), alzando solo β2 = 0,95^p, con p da 0,1 a 1e-5 (β2 da 0,995 a 0,999999), i valori migliori sono quelli "sorprendentemente grandi".
    - La differenza è paragonabile a quella tra forme di cooldown (perplexity di validazione ≈18,2–18,8 a 210M).
    - Abstract: "consistent improvements with higher values of β2 during cooldown".
  - *Modifica:* `--cooldown-beta2 0.999` (implementata, default 0 = ricetta).
    - Dall'inizio della discesa del LR, il gruppo AdamW ausiliario (embedding con la testa condivisa, norme, sink: 58,8M parametri) usa β2 = 0,999. Muon (87,7M parametri) resta invariato.
    - Uso 0,999 invece dei valori estremi del paper perché la correzione del bias di PyTorch usa il passo globale. 1 − 0,999^9155 ≈ 1, mentre 1 − 0,999995^9155 ≈ 0,044 ridurrebbe di nascosto i passi di AdamW di ≈4,7× al momento del cambio.
  - *Run:* `COOLDOWN_BETA2=0.999 AUTO_STOP=1 bash scripts/h8_3090.sh` (ramo da `mix_start.pt`, ≈5,4 h). Si confronta con il ramo H8 semplice (3,008566), che differisce solo per β2.
  - *Previsione:* effetto più piccolo che nel paper, perché qui AdamW gestisce ≈40% dei parametri. CE finale tra 0,0005 e 0,003 sotto H8 semplice, cioè sul target o sotto.
  - *Regola di decisione (fissata prima della run):*
    - CE finale ≤ target 3,0081612 → run di conferma ininterrotta (H8 + β2, ≈10 h) per il timer della Traccia C;
    - entro ±0,0005 da H8 semplice → nessun effetto misurabile di β2 a questa scala;
    - peggiore di H8 semplice di più di 0,0005 → negativa.
  - *Previsione aggiornata (2026-11-30, 21:30, prima del risultato; dettagli in `proposal/DIARIO.md`):* CE finale ≈0,0002 sotto H8 semplice (≈3,0084), cioè target mancato e caso "nessun effetto misurabile". Due stime concordano:
    - il distacco di β2 resta ≈10% del distacco H8–reference (0,10 a 13.000, 0,093 a ~15.000), che alla fine vale 0,0017;
    - il distacco è proporzionale al LR corrente (≈0,0085 × fattore di LR), come prevede Wen et al. (arXiv:2410.05192v3, Teor. 3.4–3.5) per una modifica che riduce solo il rumore. Al LR finale zero tende a zero.
    - Valori attesi: −0,0021 a 16.000, −0,0012 a 17.000, −0,0003 a 18.000.
  - **Risultato (2026-11-30, `runs/3090_h8b2/`, ramo da `mix_start.pt`, RTX 3090, seed 1337): TARGET RAGGIUNTO.**
    - Primo attraversamento a una validazione programmata all'update **18.000 (CE 3,006213 ≤ 3,0081612)**.
    - CE finale **3,003175**, cioè **−0,0054 rispetto a H8 semplice** e **−0,0071 rispetto alla reference**.
    - Tempo di processo del ramo fino all'attraversamento: 18.856,5 s. È solo il ramo, non un tempo valido per la Traccia C.
    - Throughput identico a H8 semplice (mediana 85.128 / 76.043 tok/s nelle due fasi di decadimento); picco 19,42 GiB.
    - *Curva rispetto a H8 semplice:*
      - subito dopo il cambio è dietro (+0,0058 a 9.250, +0,0055 a 9.750): è il transitorio mentre il secondo momento di AdamW si riallinea;
      - in pari a 10.500–10.750;
      - poi avanti a ogni validazione da 11.000 in poi: tra −0,0026 e −0,0039 da 12.000 a 16.500, poi **in crescita** a −0,0046 (17.000), −0,0052 (18.000) e −0,0054 (finale).
    - *La previsione aggiornata delle 21:30 è smentita:* prevedeva che il distacco si riducesse insieme al LR, fino a ≈−0,0003 a 18.000; invece è cresciuto.
      - Quindi il β2 più alto non agisce solo riducendo un rumore che sparisce quando il LR va a zero: il guadagno resta e si accumula a LR basso, come in Dremov et al.
      - Anche la previsione originale (tra 0,0005 e 0,003 sotto H8 semplice) era troppo prudente.
    - **Quale opzione ha dato cosa (detto chiaramente):**
      - L'attraversamento a 18.000 invece che a fine run (310 update, **≈11 minuti su ≈10 ore, ≈1,7%**) viene da **H8 + β2 usati insieme**: `--decay-start-tokens 1500000000` (H8) **e** `--cooldown-beta2 0.999`.
      - Reference 3,010252 (non raggiunto); solo H8 3,008566 (non raggiunto); H8 + β2 3,003175 (raggiunto).
      - Dato H8, la parte decisiva è β2 (−0,0054). **β2 da solo, senza H8, non è mai stato provato.**
      - Gli ≈11 minuti sono sotto il rumore tra run (≈4% sui tok/s) e vengono da un ramo: non sono un tempo valido per la Traccia C.
    - *Regola di decisione:* CE finale ≤ target → **run di conferma ininterrotta (H8 + β2, run completa da zero, ≈10 h, ≈2,3 $)** per il timer della Traccia C. Attraversamento atteso intorno all'update 18.000 (≈10 h di tempo di processo, se la curva si riproduce).
    - *Cautele:*
      - un solo seed;
      - il rumore tra seed sulla 3090 non è misurato. L'effetto (0,0054, coerente su 30 validazioni) è comunque più grande di qualunque differenza tra forme misurata finora;
      - la reference stessa non raggiunge il target, quindi il confronto per la Traccia C è "raggiunto contro non raggiunto" più che un rapporto tra tempi (PROTOCOL :38/:48).

**H9 (2026-11-30): H8 + forma 1−√ dall'update 9.155. Prevista negativa dal simulatore; non eseguita.**
- *Fonte:* Hägele et al., arXiv:2405.18392v3 (1−√ batte il lineare a parità di cooldown); sulla 3090 1−√ ha dato −0,0008 con il cooldown della ricetta, H8 −0,0017.
- *Modifica:* `--decay-start-tokens 1500000000 --decay-shape 1-sqrt`, ramo da `mix_start.pt`. Il controllo del resume riceve l'inizio anticipato (`lr_decay_start`), quindi il cambio di forma a 9.155 dovrebbe essere accettato; da verificare con una prova locale di 30 update.
- *Previsione prima della run (simulatore, `scripts/simulate_schedule.py`):* 1−√ da 9.155 dà −0,0018 rispetto alla reference, contro −0,0040 della forma lineare (H8). Tra le forme (1 − x)^p con p = 0,75 / 1 / 1,25 / 1,5 / 2 la migliore è quella lineare (−0,0024 / −0,0040 / −0,0035 / −0,0022 / +0,0012). Il simulatore aveva già sopravvalutato 1−√ (−0,0020 previsto, −0,0008 misurato). Coerente con Tissue et al. (arXiv:2408.11029v2, Sez. 4.6): 1−√ vince con un annealing del 10%, perde con uno del 50%.
- *Rifiutata se:* la CE finale non è almeno 0,0005 sotto H8 semplice (3,008566).
- *Ablazione:* non necessaria, perché 1−square ha già perso sulla 3090.
- *Decisione:* non si lancia (≈5,4 h). A LR di picco fisso l'asse "forma e inizio del cooldown" sembra esaurito. L'unica variante di schedule ancora aperta è il decadimento lineare fino a zero su tutta la run con LR di picco ritarato (Bergsma et al., arXiv:2502.15938v2), che richiede run complete.

**H10 (2026-11-30, pianificata): H7 sulla 3090, con LR costante e β2 a emivita costante durante la rampa.**
- *Perché ora:* le leve di schedule a LR di picco fisso sembrano esaurite (H4, H8, H9), e β2 nel solo cooldown probabilmente non sposta il finale. Secondo Wen et al. (arXiv:2410.05192v3, Teor. 3.4–3.5) il rumore della fase ad alto LR sparisce nel cooldown, mentre il progresso fatto in quella fase resta. H7 agisce proprio lì: più update dell'ottimizzatore all'inizio, a parità di token.
  - *Correzione dopo il risultato di H8 + β2 (2026-11-30, 23:03):* la frase "β2 nel solo cooldown probabilmente non sposta il finale" è **smentita**: H8 + β2 finisce −0,0054 sotto H8 semplice e raggiunge il target. H10 non serve più per raggiungere il target. Resta una leva indipendente (agisce nella fase stabile, H8 + β2 nel cooldown) per aumentare il margine o anticipare l'attraversamento; ha priorità più bassa della run di conferma di H8 + β2.
- *Fonti:*
  - Merrill et al., arXiv:2505.23971v3: il batch critico parte da quasi zero e cresce con i token visti.
  - Fazla et al., arXiv:2610.02355v1: il batch che cresce batte i batch fissi a parità di token, a ≈20 token/parametro.
  - Marek et al., arXiv:2507.07101v4 (NeurIPS 2025), Sez. 2 ed Eq. 2: quando cambia il batch si tiene fissa l'emivita di β2 in token, t = B·T·ln(½)/ln β2, quindi β2* = β2^(B*/B). β1 resta 0,9. Sez. 4.3: il LR va scalato molto meno della regola √ (≈3× da batch 1 a 1024), coerente con il braccio locale a LR costante che ha battuto la regola √.
- *Modifica:*
  - `--batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant`: 40.960 token per update dell'ottimizzatore fino all'update 1.343, 81.920 fino al 3.998, poi 163.840. Sono le stesse proporzioni della rampa locale (7% e 22% dei token); la rampa finisce molto prima del mix (9.155).
  - **Implementata il 2026-11-30:** `--batch-ramp-beta2 halflife` (default `fixed` = H7 com'è; richiede `--batch-ramp`; un resume con una regola diversa viene rifiutato; il log registra `adamw_beta2`). Durante la rampa il gruppo AdamW usa β2 = 0,95^(1/split), cioè 0,9873 con split 4 e 0,9747 con split 2; l'emivita resta ≈2,2M token invece di scendere a ≈0,55M / 1,1M. Muon (momento 0,95) e β1 restano invariati. Il cambio di β2 avviene a passi già alti, quindi la correzione del bias di PyTorch (1 − β2^t) vale ≈1 e non introduce effetti nascosti.
  - Tutto il resto come la ricetta: ordine dei dati, confini del mix e del softmax, cooldown dall'update 12.817. Si combina con H8 solo dopo (vedi sotto).
- *Scelta della lunghezza, fissata ora:* proporzionale alla run e non in token assoluti. Una rampa da 30M token sarebbe l'1% della run, e in locale il vantaggio alla fine era solo il 14% di quello a fine rampa (−0,109 contro −0,796). Sotto il batch critico un batch più piccolo non spreca token (McCandlish et al.), e il rumore in più della fase stabile viene eliminato dal cooldown (Wen et al.).
- *Previsione:* CE finale almeno 0,001 sotto la reference (≤ 3,0093), con un costo di tempo ≤ 1% (≈3 update dell'ottimizzatore in più per update programmato durante lo split 4, 1 durante lo split 2; ottimizzatore ≈1,7% per update). Da sola non raggiunge il target: serve la combinazione con H8.
- *Rifiutata se:* CE finale entro ±0,001 dalla reference (3,010252), oppure peggiore.
- *Ablazione:* β2 fisso a 0,95 durante la rampa (cioè H7 com'è). Si fa in locale prima della 3090: stesso pilot di `local1h_ramp_constant` (840 update, seed 1337) con `--batch-ramp-beta2 halflife`, ≈1,2 h. Insieme vanno fatte le repliche con i seed 42 e 2024 del braccio a LR costante, ancora in sospeso. Se l'emivita costante non è almeno pari al β2 fisso in locale, sulla 3090 si usa il β2 fisso.
- *Piano sulla 3090:*
  1. Run completa H10 (≈10 h, ≈2,3 $), che scrive il proprio `mix_start.pt`.
  2. Da quel checkpoint, ramo H10 + H8 + β2 (`--decay-start-tokens 1500000000 --cooldown-beta2 0.999`, ≈5,4 h), da confrontare con il ramo H8 + β2 (3,003175). È evidenza sulla convergenza, non un tempo per la Traccia C.
  3. Se H10 + H8 finisce sotto il target con almeno 0,0005 di margine: run di conferma ininterrotta H10 + H8 per il timer principale.
- *Rischi:* il guadagno locale viene da una run sotto 1 token/parametro e può sparire a 20; LR costante con batch 4× più piccolo può dare picchi di loss (in locale la norma massima del gradiente era 1,46 contro 1,29, senza NaN); un solo seed.

**H11 (2026-11-30, proposta, non implementata): run H8 + β2 più corta (meno token) per trasformare il margine di loss in tempo.**
- *Perché:*
  - H8 + β2 finisce 0,005 sotto il target. Con il budget pieno, però, attraversa solo all'update 18.000 invece di 18.310: ≈11 minuti su ≈10 ore, sotto il rumore tra run.
  - Con il budget di token fisso il margine non diventa tempo: la run deve finire prima.
- *A chi va il merito:* il risparmio viene dall'usare meno token, ma è possibile solo grazie a H8 + β2. Accorciare alza sempre la CE finale, e la reference non raggiunge il target nemmeno con il budget pieno.
- *Cosa dice il protocollo (`docs/PROTOCOL.md`):*
  - 2.999.910.400 token sono il tetto per B/C (:17), quindi usarne meno è permesso.
  - Vanno conservati byte, tokenizer, ordine dei dati e confini del mix (1,5B e 2,1B). I cambi di schedule del LR sono permessi se documentati (:62).
  - Valgono solo le validazioni programmate (:44–46).
  - **Da dichiarare in evidenza:** l'ultima fase di dati (mix 50/25/25 dall'update 12.817) diventa più corta, quindi la quota totale di dati L3 scende. Il flusso di dati è un prefisso dello stesso ordine e nessun confine si sposta. Se possibile, va confermato con il docente che è un cambio di schedule e non un cambio di dati (traccia D).
- *Modifica:*
  - `--decay-tokens (T − 12817) × 163840`, cioè 767.262.720 per T = 17.500, insieme a `--decay-start-tokens 1500000000 --cooldown-beta2 0.999`.
  - Il controllo dei cicli del mix passa sempre: il pattern è di 4 microbatch e l'accumulo è 4.
  - Il LR scende quindi in modo lineare da 9.155 a T.
- *Previsione (simulatore `scripts/simulate_schedule.py`):* finale misurato di H8 + β2 più la differenza del modello tra lineare 9.155→T e 9.155→18.310.
  - Gli adattamenti sul cooldown della reference (RMSE 0,0015) e sul ramo H8 (RMSE 0,0013) concordano:
    - T = 17.000 manca il target (3,0088–3,0091);
    - T = 17.250 è in pareggio, con margine +0,0003/+0,0005, troppo sottile;
    - **T = 17.500 (95,6% dei token) ≈3,0066, margine ≈+0,0015**.
  - L'adattamento sul ramo H8 + β2 stesso direbbe 16.500, ma sbaglia di 7× la differenza H8 − ref (−0,0124 contro −0,0017): scartato perché troppo ottimista.
  - Finora il simulatore ha previsto bene le perdite e sopravvalutato i guadagni. Accorciare è una perdita.
- *Guadagno atteso:* ≈0,5 h (≈5%) rispetto a una run con budget pieno; ≈0,3 h rispetto all'attraversamento a 18.000 di H8 + β2 pieno. È dello stesso ordine del rumore sui tok/s tra run (≈4%): un guadagno modesto, da presentare con cautela.
- *Piano (quando il team decide):*
  1. In `train.py`, permettere a un ramo di cambiare `decay_steps`/`total_steps` solo se riprende all'inizio della discesa del LR o prima (come per `--decay-start-tokens`). Poi test unitario e prova locale da 30 update.
  2. Ramo da `mix_start.pt` della reference con T = 17.500 (≈4,9 h) per verificare la previsione.
  3. Se finisce ≤ target con almeno 0,0005 di margine, la run di conferma ininterrotta usa T = 17.500 invece del budget pieno.
- *Rifiutata se:* il ramo manca il target o il margine è < 0,0005. In quel caso la conferma usa il budget pieno.

**Nuove ipotesi da una ricerca bibliografica (2026-12-04, H12–H17; proposte, niente implementato).**

Ho cercato tra i paper su ottimizzatori, weight decay, architettura e schedule. Gli ID arXiv sono verificati sulle pagine degli abstract. I risultati citati sono quelli dichiarati dagli autori, letti da abstract e HTML: nessuna replica completa.

Criteri di scelta per il nostro caso:
- deve abbassare la CE finale per token, perché i tok/s sono saturi (GPU al 98–99%, ottimizzatore all'1,7% dello step);
- deve restare nella fascia di dimensione (131,8M–161,1M parametri);
- deve conservare l'ordine dei dati e i confini del mix;
- deve essere provabile a basso costo: un ramo di cooldown da `mix_start.pt` (≈5,4 h), oppure un pilot locale sulla 3070 Ti (≈1,2 h) prima di qualunque run completa sulla 3090.

La ricetta ha già: ReLU², QK-norm, sink di attenzione appresi, testa condivisa con l'embedding, PLE, Muon (Nesterov, 5 passi di NS, decay 0,1) e AdamW (decay 0) per il gruppo ausiliario.

*Gruppo A, solo nel cooldown (ramo da `mix_start.pt`, confronto con H8 + β2 = 3,003175):*
- **H12, β2 di AdamW ancora più alto nel cooldown (0,9999), con correzione del bias.** Estende l'unica leva che ha funzionato.
  - Dremov et al. (arXiv:2508.01483, Sez. 6.2) trovano i valori migliori intorno a β2 ≈ 0,99999. Ci siamo fermati a 0,999 solo per la correzione del bias di PyTorch: al momento del cambio 1 − 0,9999^9155 ≈ 0,60, quindi i passi di AdamW si ridurrebbero di ≈1,3×.
  - Modifica: dal cambio in poi, tenere la correzione del bias a ≈1 per il gruppo AdamW (passo AdamW scritto a mano per quel gruppo, oppure gestione del contatore dei passi). Poi `--cooldown-beta2 0.9999`.
  - Previsione: da 0,0005 a 0,002 sotto H8 + β2. Il guadagno di 0,999 è cresciuto a LR basso, quindi una media più lunga dovrebbe aiutare ancora, ma con rendimenti decrescenti.
  - Rifiutata se resta entro ±0,0005 da H8 + β2.
- **H13, momentum di Muon più alto nel cooldown (da 0,95 a 0,98).** È la stessa idea di β2, applicata all'ottimizzatore che gestisce il 60% dei parametri: più media quando il LR è basso.
  - Anche Dremov et al. riportano un β1 più alto nel loro punto migliore di cooldown (0,9689).
  - Non ho trovato evidenza diretta su Muon: è un'ipotesi speculativa.
  - `muon.py` legge il momentum dal gruppo di parametri a ogni passo, quindi la modifica è piccola, analoga a `--cooldown-beta2`.
  - Rifiutata se resta entro ±0,0005 da H8 + β2 o peggiora.

*Gruppo B, su tutta la run.* Prima un pilot locale contro la baseline a 3 seed (variazione tra seed 0,006). Si passa alla 3090 solo se il guadagno locale è almeno 0,03, come per H10.
- **H14, cautious weight decay su Muon** (Chen et al., arXiv:2510.12402, ICLR 2026).
  - Il decay si applica solo alle coordinate in cui il segno del parametro concorda con quello dell'update.
  - Gli autori riportano una loss di validazione finale più bassa per AdamW, Lion e Muon, senza nuovi iperparametri.
  - Una riga in `muon.update_bucket`. Il nostro gruppo AdamW ha decay 0, quindi tocca solo Muon.
  - **Implementata il 2026-12-04:** flag `--cautious-weight-decay`. Con il flag spento l'update è identico alla ricetta; non si può cambiare in un resume. Test in `tests/test_cautious_weight_decay.py` (4); suite completa 59 OK.
  - Pilot locale `runs/local1h_h14_cwd` (seed 1337), partito alle 16:54.
  - **Risultato: neutro.** CE finale 3,8940 contro 3,8941 (−0,0001). Il piccolo vantaggio della fase stabile (≈−0,003) sparisce nel cooldown, quando l'LR va a 0. Niente replica; va solo nel registro.
  - **Regola pre-registrata:** CE finale ≤ 3,8881 promettente → replica con seed 42; tra 3,8881 e 3,9001 neutra; > 3,9001 negativa. La mediana dei tok/s deve restare entro ±3% della baseline, altrimenti prima un A/B pulito.
- **H15, value residual learning** (Zhou et al., arXiv:2410.17897, ResFormer).
  - I value di ogni layer ricevono un residuo dai value del primo layer.
  - Gli autori riportano la stessa loss di validazione con il 20,3% di dati di training in meno.
  - Costo: due scalari appresi per layer (ben dentro la fascia di dimensione) e una somma in più.
  - Va adattato con attenzione al nostro schema locale/globale: il primo layer è globale.
  - **Implementata e provata in locale il 2026-12-04.**
    - Flag `--value-residual`, +34 parametri. Con i pesi (1, 0) l'uscita è identica alla ricetta (entro 1e-6). 55/55 test OK.
    - Pilot `runs/local1h_h15_vr` (840 update, seed 1337): CE finale **3,8703 contro 3,8941 della baseline, cioè −0,0238**.
    - Avanti dall'update 200, picco −0,103 a 425, poi il vantaggio si riduce nel cooldown.
    - Scende sotto la CE finale della baseline già alla validazione 800: ≈5% di token in meno, solo come indicazione.
    - Stessa norma massima del gradiente (1,286), nessun NaN. Velocità identica fino al carico esterno sulla GPU verso fine run.
    - **Regola di decisione:** guadagno tra 0,006 e 0,03 → debole. Prima di decidere si replica con il seed 42.
  - **Replica con il seed 42** (`runs/local1h_h15_vr_s42`): CE finale **3,8695 contro 3,9002, cioè −0,0307**. Stessa forma di curva (picco −0,118 a 425).
    - **Replicata.** Media dei due seed **−0,027 ± 0,003** (≈4,5× la variazione tra seed della baseline) → candidata da combinare sulla 3090.
    - **Problema aperto: il costo in tempo.** Entrambe le run H15 hanno impiegato ≈5,8% di tempo di training in più (4.449 contro 4.204 s; 4.349 contro 4.110 s).
      - All'update 600 la velocità era identica, e sul PC c'era altro carico sulla GPU: è probabile che sia carico esterno.
      - Ma un costo del 5–6% annullerebbe il ≈5–8% di token risparmiati. Prima di qualunque run sulla 3090 serve un A/B di velocità pulito: run una dopo l'altra con i programmi chiusi, oppure 300 update sulla 3090.
  - **A/B di velocità fatto il 2026-12-04** (`runs/local_h15_speed_ab/`): run brevi alternate sulla 3070 Ti, confronto sulle mediane dei tok/s.
    - Fase stabile: 37.964 (baseline) contro 38.438 (H15), cioè +1,2%.
    - Cooldown con softmax completo: 31.531 contro 31.279, cioè −0,8%.
    - Entrambe le differenze sono molto dentro l'oscillazione tra finestre (±6%).
    - **Nessun costo di velocità misurabile:** il +5,8% dei pilot era carico esterno sulla GPU.
    - In locale H15 dà quindi −0,027 sulla CE finale a velocità invariata. Va confermato a 20 token/parametro sulla 3090.
- **H16, NorMuon** (Li et al., arXiv:2510.05491, ICML 2026).
  - Muon più una normalizzazione per neurone con il secondo momento, dopo l'ortogonalizzazione.
  - Gli autori riportano l'11,31% di passi di training in meno rispetto a Muon a 1,1B.
  - Poca memoria in più; statistiche per riga in più in `muon.py`.
  - **Implementata e provata il 2026-12-04:** flag `--normuon` (righe 7–10 dell'Algoritmo 1; β2 0,95, ε 1e-8, nessuna correzione del bias; momentum Nesterov e NS invariati). Test in `tests/test_normuon.py` (4); suite 63 OK.
  - Pilot `runs/local1h_h16_normuon` (seed 1337): **CE finale 3,8690 contro 3,8941 (−0,0250), promettente**. Raggiunge la CE finale della baseline verso lo step 779 su 840.
  - Tempo di training +8,2%, ma con Wallpaper Engine e Lively che caricavano la GPU (86–98%). Anche così raggiunge la CE finale della baseline a ≈4.203 s contro 4.204 s.
  - Prossimi passi: replica con il seed 42 e A/B di velocità pulito.
- **H17, attenzione con gate per testa** (Qiu et al., arXiv:2505.06708, NeurIPS 2025).
  - Un gate sigmoide per testa dopo SDPA.
  - Gli autori riportano guadagni costanti a 1,7B e su MoE da 15B, e nessun sink di attenzione.
  - Noi abbiamo già i sink appresi, quindi parte del beneficio potrebbe essere già coperta; la non-linearità invece è nuova.
  - Il gate per testa costa d_model × n_heads parametri per layer (≈92k in totale).
- IMU-1 (Grigorev, arXiv:2602.02522) combina su un modello piccolo QK-norm, gate per testa, value residual, NorMuon con cautious weight decay e muP. H14–H17 sono proprio gli ingredienti che ci mancano: gli autori riportano, a 70M, una loss di training più bassa del 5,21% con tutto combinato.

*Controllate e non proposte, con il motivo:*
- **AdamC / weight decay corretto** (Defazio, arXiv:2506.02285; Chou, arXiv:2512.08217). Corregge un aumento della norma del gradiente alla fine del training. Nei nostri log la norma mediana del gradiente non sale: la reference passa da 0,222 a 9–10k a 0,215 a 18k, H8 + β2 da 0,217 a 0,224. Il meccanismo da correggere quindi non c'è. Inoltre il nostro gruppo AdamW non ha decay, e il decay di Muon è già moltiplicato per il LR.
- **Fusione di checkpoint WSM al posto della discesa del LR** (Tian et al., arXiv:2507.17634) ed **EMA a posteriori**. La media dei pesi non aiuta quando il LR scende a zero; l'avevamo già scartata (LAWA / SWA).
- **Polar Express** (arXiv:2505.16932) e **Gram Newton-Schulz**. Rendono l'ortogonalizzazione più veloce o più precisa, ma l'ottimizzatore pesa l'1,7% dello step. Al più un'aggiunta, non un'ipotesi a sé.
- **Warmup della lunghezza di sequenza** (Li et al., arXiv:2108.06084). Cambia quali token condividono un update e il batching: va dichiarato come cambio dell'ordine dei dati, più vicino alla traccia D. E la GPU è già satura.
- **Value embedding** (modded-nanogpt). Una tabella in più da 32.768 × 640 sono ≈21M parametri, fuori dalla fascia di dimensione.
- **Logit soft-capping.** Non ho trovato evidenza chiara di una loss più bassa a piccola scala.
- **Ritaratura del LR di picco** (Wen et al., arXiv:2509.02046, "le baseline sono poco tarate"). Richiede diverse run complete.

*Ordine suggerito:*
1. H12: la più economica, e costruisce sul risultato che abbiamo.
2. H13.
3. Pilot locali di H15, H14 e H16, uno per sera (≈1,2 h ciascuno).
4. Le migliori in locale, insieme a H10, sulla 3090.

## Regola di decisione dopo il pilot

- Molti graph break **e** pause della GPU visibili → **H1** è l'esperimento principale (H3 può essere aggiunta dopo come modifica separata, con ablazione separata).
- GPU già satura (nessuna pausa) o pochi break → si abbandona H1. Si esegue **H2** se il tempo di compilazione è una frazione rilevante della run; altrimenti si riporta un risultato negativo per H1 con le misure.
- La regola è fissata qui, prima di vedere i risultati del pilot.
- **H4 non dipende dal pilot.** I suoi rami partono da `stage1_end.pt` della reference, quindi possono partire appena la reference ha superato l'update 12.817, in parallelo al lavoro su H1/H2. La regola di decisione per H4:
  - 1−√ attraversa prima del lineare **e** 1−square attraversa dopo → si esegue la conferma ininterrotta con 1−√;
  - altrimenti → si riporta H4 come negativa o non conclusiva, con le curve dei rami.
- **H6:** si esegue il microbenchmark dei backend di loss nella stessa sessione del pilot.
  - Un backend chiaramente più veloce nella sua fase diventa candidato (controllo di equivalenza + breve controllo del throughput end-to-end).
  - Altrimenti si riporta "Liger è il più veloce per le nostre forme" come negativo misurato.
- **D1 (MFU) si calcola prima di investire in H1.** Una MFU alta senza pause della GPU rende improbabile che H1 ripaghi, e questo viene dichiarato come motivazione se H1 viene abbandonata.

## Strumentazione (SIA reference SIA candidato): implementata

Timer monotono del processo, timer secondario dal primo update, `target.pt` al primo attraversamento programmato, log dell'ambiente, costi di ogni salvataggio e di ogni validazione, cache di compilazione vuota per ogni run, e le opzioni per i pilot. Dettagli, definizioni dei timer e comandi sono in `proposal/INSTRUMENTATION.md`. È verificata su CPU e, il 2026-11-25, su GPU nel pilot di sviluppo locale sulla 3070 Ti (M7); va ancora confermata sulla 3090.

## Pilot e controllo di correttezza

0. **Pilot di sviluppo locale (RTX 3070 Ti 8 GB, WSL2): fatto il 2026-11-25, vedi M7.** Eseguito `scripts/profile.sh` con `EXTRA_TRAIN_ARGS="--micro-batch 2 --grad-accum 40 --eval-interval 50"` (mantenuti 163.840 token/update), `PILOT_STEPS=120`, `PROFILE_WINDOW=60:10`, `PILOT_SAVE_INTERVAL=60`, `TARGET_LOSS=8`, su un sottoinsieme preparato con `STAGE1_TOKENS=65536000 MIX_START_TOKENS=32768000 DECAY_TOKENS=6553600`. Lo script di lancio è salvato in `runs/pilot_local_3070ti_b/pilot_local.sh`. Registrato come *pilot di sviluppo locale, non evidenza sulla 3090*; le proporzioni tra le fasi differiscono dalla 3090.
1. Sulla 3090 noleggiata: installare, verificare gli artefatti, eseguire gli unit test su Linux, preparare e validare i dati (CPU/rete; tempo riportato a parte).
2. **Pilot di profiling** della reference con `scripts/profile.sh` (300 update, finestra del profiler `PROFILE_WINDOW=100:3` — M7 ha mostrato che 10 update danno una trace di ~1 GB — timer di fase, log di graph break/ricompilazioni, `nvidia-smi dmon`). Etichettato come pilot, non come risultato. Si applica la regola di decisione qui sopra.
   - Nella stessa sessione: il microbenchmark dei backend di loss (H6) e il calcolo della MFU (D1) dai token/s a regime del pilot.
   - Anche un breve pilot con `--sampled-softmax off`: usa la loss sul vocabolario completo a ogni update, quindi misura il throughput della fase di cooldown senza bisogno di un checkpoint (i pesi non influenzano la velocità).
3. Correttezza del candidato: una breve run di N update per reference e candidato sugli stessi dati con lo stesso seed. Si confrontano le loss update per update: devono essere identiche per H1/H3; per H2 si riportano le differenze. Si controlla il numero di graph break prima e dopo.
4. Microbenchmark a regime della regione interessata (sincronizzato, con riscaldamento, ripetuto), etichettato separatamente dal training end-to-end.

## Costi

- GPU: 1× RTX 3090 24 GB noleggiata. Entrambe le run complete devono usare **la stessa istanza**, idealmente on-demand e mantenuta per entrambe le run. Provider TBD.
- Circa 11 h per run completa. Reference + candidato ≈ 22 h; con ablazione ≈ 33 h; più setup, preparazione dei dati, profiling e pilot (≈ 3–6 h). Seed 1338/1339 solo se il budget lo permette.
- CPU, RAM, storage e tempo di preparazione dei dati riportati a parte.

## Altri campi

- **Politica della cache del compilatore:** cache vuota per entrambe le run (svuotare la cache di TorchInductor prima di ogni run) per il risultato principale. Eventuali numeri con cache calda sono etichettati come tali.
- **Condizioni di arresto:** fermarsi alla validazione qualificante + checkpoint del target salvato, poi lasciar finire la run se vogliamo anche la curva completa (il timer si è già fermato). Interrompere in caso di loss NaN/inf o divergenza. In caso di interruzione: conservare i log, contabilizzare i token ripetuti e la ricompilazione al riavvio, e preferire una singola run di conferma ininterrotta.
- **Valutazione finale:** `scripts/evaluate_loss.py` (batch 20, BF16) e la suite completa di 4 task con `scripts/evaluate.py` (senza `--limit`) sui checkpoint del target. Risultati sul development set finché non viene fornito un test set separato.
- **Riferimenti principali:**
  - Hägele et al. 2024, arXiv:2405.18392v3 (H4).
  - Wijmans et al. 2024, arXiv:2411.09009v2 (H6).
  - Chowdhery et al. 2022 (PaLM), arXiv:2204.02311v5 (D1).
  - McCandlish et al. 2018, arXiv:1812.06162v1 (D2, batch).
  - Zhang et al. 2024, arXiv:2410.21676v4 (batch).
  - Li, Zhang & He 2022, arXiv:2108.06084v4 (scartata).
  - Soft-MTP, arXiv:2610.38331v1, e Gloeckle et al. 2024, arXiv:2404.19737v1 (scartate).
  - Mohan et al., CheckFreq, USENIX FAST 2021 (H3).
  - Blog di PyTorch "Accelerating PyTorch with CUDA Graphs" (H1).
  - I numeri marcati "da un riassunto" non sono stati letti testualmente e vanno verificati prima di citarli.
  - Modded-NanoGPT (revisione TBD); Cramming (Geiping & Goldstein 2022); FlashAttention 1/2 (Dao et al.); PyTorch 2 / `torch.compile` (Ansel et al. 2024); Mixed Precision Training (Micikevicius et al. 2017); McCandlish et al. 2018 (dimensione critica del batch). Versioni esatte da fissare quando usati.
- **Rischi noti:**
  - La reference potrebbe non raggiungere il target sul corpus ricostruito.
  - Gli speedup possibili potrebbero essere piccoli, perché la ricetta è già ottimizzata.
  - Variabilità della macchina noleggiata (temperatura, altri utenti, storage); interruzioni.
  - I guadagni di throughput che rallentano la convergenza non contano.

## Registro degli esperimenti (ledger)

| Run | Modifica / ipotesi | Seed | Token | Ore GPU | Risultato / stato | Prossima decisione |
|---|---|---:|---:|---:|---|---|
| M1 (CPU) | microbenchmark della costruzione dei candidati | — | — | 0 | ≈0,2 ms/microbatch | scartare l'idea dei candidati su CPU |
| M2–M4 | log storico + stima dei FLOP | — | — | 0 | vedi "Misure" | ordinare H1 > H2 > H3 |
| local-pilot | ricetta di reference sulla 3070 Ti (solo sviluppo; micro-batch 2 × 40, sottoinsieme da 65M token) | 1337 | 120 update | ≈0,2 | 1 graph break (Liger), 8 ricompilazioni di Muon, ≈38,7k tok/s, CE di validazione 6,41 a 100; tutti i percorsi CUDA della strumentazione OK (M7) | H1 indebolita, H2 piccola; H4 ora principale attesa; finestra del profiler 3 update |
| local1h-baseline-frozen | primo tentativo di local1h-baseline (2026-11-26) | 1337 | fermata a 420 update | ≈0,6 | l'intera VM WSL si è bloccata durante la scrittura di `mix_start.pt` (file troncato, 142 MB); nessun errore nei log; serviva riavviare il PC; causa non stabilita (nessun limite di memoria in `.wslconfig`) | rifatta da zero; dati già preparati |
| local1h-baseline | ricetta di reference sulla 3070 Ti (solo sviluppo), 840 update con le proporzioni della ricetta: stage 1 588, mix a 420, cooldown lineare 252; micro-batch 2 × 40, sottoinsieme da 138M token, senza timer di fase | 1337 | 137.625.600 | ≈1,2 | completata; CE di validazione finale **3,8941**; mediana ≈34,4k tok/s | controllo per il ramo locale H4 |
| local1h-H4-sqrt | ramo con cooldown 1−√ da `stage1_end.pt` di local1h-baseline (`--decay-shape 1-sqrt`; LR verificato nel log) | 1337 | 41.287.680 (ramo) | ≈0,4 | CE di validazione finale **3,9315** (+0,0374 rispetto al lineare); di poco migliore a 600 (4,1314 contro 4,1356), peggiore in tutte le valutazioni successive (625–840); un solo seed; il rumore del resume, misurato da local1h-lin-branch, è ≤0,0001, quindi il distacco è ≈370 volte quel rumore, ma la varianza tra seed non è misurata | negativo a questa scala minuscola e poco allenata (CE ≈3,9, target 3,008); non decide H4 sulla 3090, dove resta previsto il test a ramo dal vero `stage1_end.pt` |
| local1h-lin-branch | controllo: ramo con cooldown lineare ripreso dallo stesso `stage1_end.pt` (`--decay-shape linear`) | 1337 | 41.287.680 (ramo) | ≈0,4 | CE di validazione finale **3,8940** contro 3,8941 senza interruzioni; differenza massima sulle 11 valutazioni del cooldown 0,0001; throughput del ramo ≈30,7k tok/s, uguale al ramo H4 (≈31,0k) | ripartire da `stage1_end.pt` è un protocollo fedele; il distacco locale di H4 (+0,0375 rispetto a questo ramo) non è rumore del resume |
| local1h-s42 / s2024 | replica sui seed: baseline lineare completa + ramo 1−√ dal proprio `stage1_end.pt`, seed 42 e 2024 (il seed cambia inizializzazione e ordine dei dati) | 42, 2024 | 4 × (137,6M o 41,3M di ramo) | ≈3,1 | lineare 3,9002 / 3,8967, 1−√ 3,9378 / 3,9327 → **+0,0376 / +0,0360**; su 3 seed +0,0370 ± 0,0009 (variazione tra seed della baseline 0,006) | perdita di H4 confermata a questa scala |
| local1h-square | ramo `1-square` dal `stage1_end.pt` del seed 1337 (ablazione del meccanismo) | 1337 | 41.287.680 (ramo) | ≈0,4 | finale **3,8699** (−0,0242 rispetto al lineare); dietro al lineare fino a 725, davanti dal 750 | ordine monotono rispetto a "LR alto più a lungo"; un solo seed |
| local1h-lin07 | ramo `linear-0.7` (lineare abbassato, Dremov et al. 2025), nuova scelta di `--decay-shape`; LR all'update 600 = 0,7 × lineare (4,02e-4) verificato | 1337 | 41.287.680 (ramo) | ≈0,4 | finale **3,9258** (+0,0317 rispetto al lineare) | come previsto per un regime poco allenato; un solo seed |
| profile-pilot | reference sulla 3090, `profile.sh` | 1337 | 300 update | | non iniziato | applicare la regola di decisione |
| reference | ricetta invariata + strumentazione (`runs/3090_h4/ref_3090`, cache fredda, RTX 3090 su Vast) | 1337 | 2.999.910.400 | ≈10,2 | fatta il 2026-11-29: CE di validazione finale **3,010252** → target **non raggiunto** (+0,0021; storico 3,008161); tempo di processo fino alla validazione finale 36.612,7 s (storico 39.633 s, confini diversi); mediana tok/s stable-L2 87.276, mix 86.127, cooldown 76.805; picco 19,24 GiB | per Track C il tempo al target della reference è "non raggiunto"; per PROTOCOL :38/:48 il quasi-attraversamento non si arrotonda |
| candidate | H1: custom op + CUDA graphs (provvisoria) | 1337 | ≤ 2.999.910.400 | | non iniziato | |
| ablation | H1 separata: solo custom op / solo CUDA graphs | 1337 | ≤ 2.999.910.400 | | non iniziato | |
| H4-branch-sqrt | cooldown 1−√ da `stage1_end.pt` della reference | 1337 | 899.973.120 (ramo) | ≈3,4 | fatto: finale **3,009424** (−0,0008 rispetto alla ref), non raggiunto; avanti in tutte le valutazioni del cooldown (massimo −0,034 a 14.250) | distacco finale dentro il rumore plausibile; nessun attraversamento anticipato |
| H4-branch-square | cooldown 1−square (ablazione del meccanismo; in locale la forma migliore) | 1337 | 899.973.120 (ramo) | ≈3,4 | fatto: finale **3,016113** (+0,0059 rispetto alla ref), non raggiunto; dietro in tutte le valutazioni | ordine locale ribaltato a ≈14 token/parametro |
| H4-confirm | run completa ininterrotta, `--decay-shape 1-sqrt` | 1337 | ≤ 2.999.910.400 | ≈11 | **non eseguita**: nessun ramo ha attraversato | — |
| H8-branch | discesa lineare del LR dall'update 9.155 (`--decay-start-tokens 1500000000`), ramo da `mix_start.pt` della reference; confini di dati e softmax invariati | 1337 | 1.499.955.200 (ramo) | ≈5,4 | fatto il 2026-11-30: finale **3,008566** (−0,0017 rispetto alla ref), **non raggiunto per 0,0004**; avanti in tutte le valutazioni (massimo −0,051 a 13.000); il simulatore prevedeva −0,0040 | non conclusiva per la regola; ingrediente candidato per una run combinata |
| H8+β2-branch | H8 + `--cooldown-beta2 0.999` (solo gruppo AdamW, dall'update 9.155), ramo da `mix_start.pt` della reference (`runs/3090_h8b2/`) | 1337 | 1.499.955.200 (ramo) | ≈5,4 | fatto il 2026-11-30: **target raggiunto all'update 18.000 (3,006213)**; finale **3,003175** (−0,0054 rispetto a H8 semplice, −0,0071 rispetto alla ref); dietro fino a ≈10.750, avanti in tutte le valutazioni da 11.000, distacco in crescita alla fine | per la regola: run di conferma ininterrotta |
| H8+β2-confirm | run completa ininterrotta con `--decay-start-tokens 1500000000 --cooldown-beta2 0.999` | 1337 | ≤ 2.999.910.400 | ≈10 | non iniziata (serve l'ok del team) | tempo al target per la Traccia C |
| H11-branch | H8 + β2 con budget ridotto, T = 17.500 (`--decay-tokens 767262720`), ramo da `mix_start.pt`; serve una modifica controllata a `train.py` | 1337 | 1.367.244.800 (ramo; 2.867.200.000 in totale) | ≈4,9 | proposta, non implementata; simulatore ≈3,0066 (margine ≈+0,0015) | se ≤ target con margine ≥ 0,0005: run di conferma con T = 17.500 |
| H12-branch | H8 + `--cooldown-beta2 0.9999` con correzione del bias tenuta a ≈1 dal cambio, ramo da `mix_start.pt` | 1337 | 1.499.955.200 (ramo) | ≈5,4 | proposta il 2026-12-04, non implementata | se ≥ 0,0005 sotto H8 + β2 (3,003175): 0,9999 nella run di conferma |
| H13-branch | H8 + β2 + momentum di Muon 0,98 dall'update 9.155, ramo da `mix_start.pt` | 1337 | 1.499.955.200 (ramo) | ≈5,4 | proposta il 2026-12-04, non implementata | stessa regola di H12 |
| H14/H15/H16/H17-local | pilot `local1h` sulla 3070 Ti: cautious weight decay (Muon) / value residual / NorMuon / attenzione con gate per testa | 1337 (+42 se positivo) | 137.625.600 ciascuno | ≈1,2 ciascuno | **H15 fatta il 2026-12-04: seed 1337 −0,0238, seed 42 −0,0307 (media −0,027 ± 0,003, replicata)**; **H14 neutra il 2026-12-04: 3,8940 contro 3,8941 (−0,0001), non replicata**; **H16 promettente il 2026-12-04: seed 1337 3,8690 contro 3,8941 (−0,0250); raggiunge la CE finale della baseline verso lo step 779/840 (−7% di token); tempo +8,2% con carico esterno sulla GPU → in attesa di seed 42 e A/B di velocità pulito**; H17 proposta, non implementata | H15: A/B di velocità pulito (+1,2% / −0,8%, nessun costo); da combinare sulla 3090 |
| Combo-3090 | RTX 3090 da zero: H8 (decay da 1,5B token) + β2 0,999 nel cooldown + H15 value residual + H16 NorMuon; `scripts/combo_3090.sh`, `runs/combo_h8b2_h15_h16` | 1337 | 2.999.910.400 | ≈10,1 (36.106 s di training) | **2026-12-09: target superato all'update 17.000 (CE 3,007039, 33.309,5 s); CE finale 2,987905 (ref 3,010252, H8+β2 3,003175; −0,0223 / −0,0153). Regola pre-registrata (≤17.750) → POSITIVO.** ≈44 min (−7,3%) prima del passaggio di H8+β2 (18.000; tempo stimato con quello della ref); velocità pura −1,4% del tempo totale rispetto alla ref. Archivio sha256 22016491…03eb. Un solo seed | Miglior candidato Track C; replicare (seed 42) prima di un'affermazione finale |
| Combo-3090-s42 | Replica con seed 42 di Combo-3090 (`scripts/combo_seed42_3090.sh`, cambia solo `--seed 42`: init + ordine dei dati) | 42 | 2.999.910.400 | ≈10,1 | **2026-12-10: REPLICATA.** Target superato all'update 16.750 (CE 3,008017, margine 0,00015; 33.469,4 s); CE finale 2,9840 (s1337 2,9879). Tempo al target sui due seed ≈33.390 s (9 h 16 min) contro ≈35.940 s per H8+β2 → ≈−42 min (−7%). Throughput 2% più basso della s1337 a parità di codice e hardware (variabilità tra run). Lanciata il 2026-12-09 alle 21:16 UTC (tentativo 3; i tentativi 1-2 persi per riavvii del container prima dello step 1). Archivio sha256 25a777b0…d296 Regola: passaggio ≤17.750 replicata; 18.000 parziale; ≥18.250/nessuno non replicata. Previsione 16.750–17.500 | Necessaria prima di un'affermazione finale per Track C |
| H18-3090 | Combo con budget più corto: 16.000 update, cambia solo `DECAY_TOKENS=521502720` (`scripts/next_3090.sh`, `runs/h18_combo_T16000`) | 1337 | 2.621.440.000 | ≈8,9 previste | **IN CORSO**, lanciata il 2026-12-15 alle 14:39 UTC; limite di potenza sceso da 390 a 195 W dopo circa 10 min: i tempi NON sono validi per la Track C (la regola basata sugli update resta applicabile). Regola (scritta il 2026-12-10): passaggio ≤15.750 positivo; 16.000 positivo debole; non raggiunto negativo | In attesa |
| H10-combo-3090 | Combo + `--batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant` (`scripts/next_3090.sh`, `runs/h10_combo_ramp`) | 1337 | 2.999.910.400 | ≈10,2 previste | **RINVIATA** il 2026-12-15 (limite di potenza della GPU sceso a 195 W), non eseguita. Regola (scritta il 2026-12-10): passaggio ≤16.500 e tempo ≤32.400 s positivo; 16.750–17.000 neutro; ≥17.250 negativo | In attesa |
| H19-locale | Sweep del weight decay di Muon sulla combo locale, 3070 Ti, 840 update (`runs/local1h_h19/h19local.sh`): λ 0,1 / 1,328 / 2,188 / 6,764 / 0,496 | 1337 | ≈138M per braccio | ≈1,2 per braccio | **2026-12-15: NEGATIVA in locale.** CE finale: A 3,9245, E (0,496) 3,9223, B (1,328) 3,9238, C (2,188) 3,9308, D (6,764) 4,0515. Il migliore, E, batte A di 0,0022, sotto il rumore di 0,006; un solo seed | Nessuna run 3090 proposta; si tiene λ 0,1. Il TPP locale (0,94) è fuori dall'intervallo della legge (20–1280): il test non la verifica alla scala della 3090 |
| H9-branch | H8 + `--decay-shape 1-sqrt` dall'update 9.155, ramo da `mix_start.pt` | 1337 | 1.499.955.200 (ramo) | 0 | **non eseguita**: il simulatore prevede −0,0018 rispetto alla ref, peggio di H8 lineare (−0,0040) | asse forma/inizio del cooldown esaurito a LR di picco fisso |
| H10-local | sulla 3070 Ti (pilot `local1h`, 840 update): `local1h_h10_halflife` (rampa a LR costante + `--batch-ramp-beta2 halflife`, seed 1337) e `local1h_ramp_constant_s42` (replica della rampa a LR costante, seed 42); il seed 2024 è rinviato per mancanza di tempo | 1337, 42 | 137.625.600 ciascuna | ≈2,4 | run 1 fatta il 2026-11-30: finale **3,7869** contro 3,7849 con β2 fisso (+0,0020, sotto la variazione tra seed 0,006: nessuna differenza misurabile); −0,1072 rispetto alla baseline. Run 2 fatta il 2026-12-01 (seed 42, β2 fisso): finale **3,7850** contro 3,9002 della baseline seed 42 (**−0,1152**; seed 1337 −0,1092; su 2 seed −0,112 ± 0,003); sotto la CE finale della baseline già all'update 675 (≈20% di token in meno) | regola soddisfatta (guadagno ≥ 0,03): H10 sulla 3090 si può lanciare, dopo la run di conferma di H8 + β2; `halflife` ammesso ma equivalente a β2 fisso |
| H10 | run completa con `--batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant` (+ β2 scelto in locale) | 1337 | 2.999.910.400 | ≈10 | non iniziato | se ≥0,001 sotto la ref: ramo H10 + H8 dal suo `mix_start.pt` |
| H10+H8-branch | ramo da `mix_start.pt` di H10 con `--decay-start-tokens 1500000000 --cooldown-beta2 0.999` (H10 + H8 + β2) | 1337 | 1.499.955.200 (ramo) | ≈5,4 | non iniziato | se sotto il target con ≥0,0005 di margine: run di conferma ininterrotta |
| M6 | stima a mano della MFU dal log storico | — | — | 0 | ≈51 TFLOP/s ottenuti; picco TBD | calcolare D1 sulla nostra 3090 |
| H6-microbench | loss `liger` vs `torch` vs `chunked`, nostre forme | — | — | ≈0,1 | fatto il 2026-11-28 (3070 Ti): Liger il più veloce alla forma della 3090 del 26–43%; `torch` non disponibile | stop: si tiene `liger`; ripetizione di 5 min sulla 3090 |
| H6-microbench-3090 | stesso microbenchmark sulla RTX 3090 a noleggio (40.960 righe; qui l'autotuning GEMM di Inductor è attivo, sulla 3070 Ti no) | — | — | ≈0,2 | fatto il 2026-11-28: Liger 26,66 / 35,57 / 90,52 ms contro il miglior chunked compilato 36,38 / 51,28 / 121,39 ms (P = 10.240 / 14.336 / completo) → Liger da 1,34× a 1,44× più veloce; loss entro 1e-6 | **H6 chiusa negativa sulla 3090: si tiene `liger`** |
| H6-e2e-local | Liger contro chunked-8192 compilato nel training locale vero: pilot stabile (120 update) + rami di cooldown da 60 update da `local1h_baseline/stage1_end.pt` | 1337 | — | ≈0,6 | stabile 38,1k contro 38,3k tok/s (+0,5%); cooldown 29,0k contro 33,2k (+14,6%); loss entro 2e-4; chunked senza graph break | guadagno solo alla forma locale; opzionale per le run di sviluppo |
| D1 | MFU per fase, reference (e candidato) | — | — | 0 (dai log) | non iniziato | margine per H1 |
