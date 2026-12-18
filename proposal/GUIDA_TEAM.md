# Guida di lavoro del team (Traccia C)

Questa guida dice **come lavoriamo in tre in parallelo** senza perdere la possibilità di capire, alla fine, cosa ha funzionato. Le ipotesi e le misure stanno in [PROPOSAL.md](PROPOSAL.md) (versione italiana: [PROPOSAL_IT.md](PROPOSAL_IT.md)). Le regole del corso stanno in `AGENTS.md` e `docs/PROTOCOL.md` e valgono sempre più di questa guida.

## Il flusso in breve

1. **Run di riferimento sulla 3090**, tutti insieme: la ricetta invariata con la strumentazione. Dà i numeri con cui si confronta tutto il resto.
2. **Lavoro in parallelo**: ognuno implementa le proprie idee sul proprio branch, ogni idea dietro un flag.
3. **Mini run sulla 3070 Ti**: ognuno, prima di unire, fa la mini run **baseline** e la mini run **con la sua idea**, sulla stessa macchina e con lo stesso script.
4. **Join**: si uniscono le idee che hanno superato la mini run, in ordine (sistema → schedule → architettura), con un test dopo ogni unione.
5. **Mini run con tutto acceso**, poi la **run grande** sulla 3090.

## Regole che valgono per tutti

- **Le baseline e i file di riferimento non si toccano** (`baselines/`, validazione, tokenizer). I controlli esistenti non si indeboliscono mai.
- **Un'idea = un flag**, spento per default. Con tutti i flag spenti il codice deve comportarsi **esattamente** come la ricetta di riferimento. L'esempio da copiare è `--decay-shape` in `train.py`: default `linear`, cioè il comportamento originale.
- **Non cambiare i default** di `scripts/train.sh` o di `train.py`: le idee si attivano solo con il flag.
- **Ogni numero viene da un log.** Non si scrivono numeri "a memoria" o stimati come se fossero misure.
- **Anche i risultati negativi vanno nel ledger** (sezione "Registro degli esperimenti" della proposta). Un'idea che non funziona è un risultato.
- Prima di ogni run lunga sulla 3090 ci si mette d'accordo: costa ore di GPU (una run completa è stimata in ≈11 ore nella proposta).

## 1. Run di riferimento sulla 3090

Su Linux con la 3090, dalla cartella del repo:

```bash
bash scripts/install.sh
source .venv/bin/activate
python -m pip freeze > environment.txt
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

Preparare i dati una volta sola (CPU, disco e rete; niente GPU), poi verificarli:

```bash
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

Prima il **pilot di profiling** (corto, decide le priorità), poi la **reference** completa:

```bash
GPU_ID=0 PILOT_STEPS=300 PROFILE_WINDOW=100:3 OUT_DIR=runs/pilot_profile_3090 bash scripts/profile.sh
GPU_ID=0 OUT_DIR=runs/reference bash scripts/train.sh
```

**Cosa conservare della reference** (serve a tutti dopo):

- `runs/reference/metrics.jsonl`, `train.log`, `environment.txt`: throughput, tempo al target, curva della loss.
- `runs/reference/target.pt`: dice quando la reference ha raggiunto il target.
- `runs/reference/stage1_end.pt`: **indispensabile per H4**, perché i rami di cooldown ripartono da qui senza rifare tutto il training.
- La riga nel ledger con i numeri presi dai log.

`runs/` non è versionata da git: copiate questi file in un posto condiviso (Drive o simile), non solo sulla macchina noleggiata.

## 2. Lavoro in parallelo

- Ognuno lavora sul **proprio branch**, partendo dallo stesso commit di main (quello della reference):

  ```bash
  git switch main
  git pull
  git switch -c nome/idea      # es. marco/value-embeddings
  ```

- Tenete il branch **piccolo**: solo i file che servono all'idea. Meno righe toccate in `train.py` e `model.py`, meno conflitti al join.
- Aggiungete il flag in `parse_args()` di `train.py` con un `help` chiaro e un default che lascia tutto com'era.
- Se il flag cambia il modello o la schedule, deve essere **salvato nel checkpoint e controllato al resume**, come fa `check_decay_shape_resume` per `--decay-shape`.
- Aggiungete almeno un test in `tests/` (sulla CPU basta un modello minuscolo): con il flag spento il risultato è identico, con il flag acceso fa quello che dice.
- Se l'idea aggiunge parametri, controllate che il totale resti nel range consentito (131.846.415–161.145.617; la reference ne ha 146.496.016).

## 3. Mini run sulla 3070 Ti (WSL2)

Serve a trovare i problemi grossi prima che costino ore di 3090. **Non è un risultato della Traccia C.**

### Una volta sola: preparare WSL

Da PowerShell su Windows:

```powershell
wsl --install -d Ubuntu-22.04
```

Poi dentro Ubuntu. Il repo va **copiato** nel filesystem Linux, perché lavorare su `/mnt/c/...` (OneDrive) è lento:

```bash
python3 -m pip install --user uv
~/.local/bin/uv python install 3.12
PY312="$(~/.local/bin/uv python find 3.12)"     # prima di entrare nel repo
rsync -a --delete /mnt/c/PERCORSO/DEL/REPO/ ~/ProjectFDS/
cd ~/ProjectFDS
PYTHON_BIN="$PY312" bash scripts/install.sh
```

L'installer finisce stampando versione di torch, versione di flash-attn e nome della GPU. La GPU arriva in WSL dal driver Windows: non serve installare driver dentro Ubuntu.

Dopo ogni modifica fatta su Windows, ripetete il `rsync` (oppure lavorate direttamente con git dentro `~/ProjectFDS`).

### Ogni volta: baseline, poi la propria idea

```bash
cd ~/ProjectFDS
bash scripts/pilot_local.sh baseline
bash scripts/pilot_local.sh h4_sqrt --decay-shape 1-sqrt     # esempio: nome + flag della vostra idea
python3 scripts/compare_pilots.py runs/local_baseline runs/local_h4_sqrt
```

- Lo script usa per tutti gli stessi dati (`data/pilot_subset_3070ti`, ≈157 MB), la stessa schedule ridotta, lo stesso seed, 120 update, micro-batch 2 × 40 (sempre 163.840 token per update) e una finestra del profiler di 3 update.
- La **prima volta** prepara i dati: serve internet e, nel nostro pilot, ci sono voluti circa 20 minuti. Le volte dopo li riusa.
- Nel pilot M7: circa 105 s dal lancio al primo update (compilazione), poi circa 4,2 s per update. In totale **circa 10 minuti** per mini run, dati esclusi.
- Ogni mini run scrive in `runs/local_NOME/`. Lo script si rifiuta di sovrascrivere una cartella che contiene già un training: usate un nome nuovo.
- Ogni run salva checkpoint da ≈1,4 GB: cancellate quelli che non servono.
- La **baseline va rifatta sulla propria macchina**: i confronti valgono solo tra run fatte sullo stesso PC.

### Cosa guardare

`compare_pilots.py` stampa, tutto preso dai `metrics.jsonl`:

| Colonna / sezione | Cosa controllare |
|---|---|
| `steps` | arriva a 120 (nessun crash) |
| `1st upd s` | tempo fino al primo update: se esplode, l'idea rallenta la compilazione |
| `tok/s med`, `vs ref` | throughput rispetto alla baseline **della stessa macchina** |
| `peak GiB` | memoria: sulla 3090 ci sono 24 GB, ma il micro-batch è 20 invece di 2 |
| `params` | dentro il range consentito |
| CE di validazione | nessun NaN, scende come la baseline o meglio; 120 update sono troppo pochi per dire se un'idea migliora la CE finale |
| differenza della train loss | **con il flag spento deve essere quasi 0**: la GPU non è perfettamente deterministica, e due baseline identiche nel nostro test differivano di 1,9e-5 allo step 10. Differenze molto più grandi indicano che il flag spento cambia qualcosa |
| argomenti cambiati | ci sono solo i flag della vostra idea |

Controllate anche `train.log`: nel pilot M7 c'era **un solo graph break** (Liger, `model.py:454`) e 8 ricompilazioni di Muon `update_bucket`. Se ne compaiono altri, li ha introdotti la modifica.

### Cosa la mini run NON dice

- I tempi assoluti sulla 3090 e il tempo al target.
- Se un'idea migliora davvero la CE (H4, value embeddings…): va giudicato sulla 3090.
- Se il micro-batch 20 ci sta in memoria con la vostra modifica.

### Da sapere (problemi già incontrati)

- **`PermissionError: ... 'nvcc'`** durante la compilazione: in WSL il `PATH` di Windows contiene una cartella protetta. `pilot_local.sh` lo toglie già; se lanciate altri script a mano, usate un `PATH` solo Linux.
- Con una finestra del profiler lunga (`60:10`) il trace era ≈1 GB: per questo lo script usa `60:3`.
- Su Windows nativo (non WSL) 2 test unitari falliscono per l'ambiente: i test vanno fatti in WSL o su Linux.

## 4. Join

1. Ognuno porta: il branch, l'output di `compare_pilots.py` (baseline contro la propria idea) e la riga nel ledger.
2. **Criteri per entrare nel join**: la mini run arriva in fondo, niente NaN, nessun nuovo graph break inatteso, flag spento uguale alla baseline, parametri nel range, test che passano.
3. **Ordine di unione**, una idea alla volta su main:
   1. **modifiche di sistema** (compilazione, checkpoint asincroni…): non cambiano la matematica, quindi la loss deve restare uguale;
   2. **schedule** (H4, cooldown);
   3. **architettura** (es. value embeddings): per ultima, perché cambia tutto e rende inutilizzabile `stage1_end.pt` della reference.
4. Dopo **ogni** unione:

   ```bash
   python -m unittest discover -s tests -v
   bash scripts/pilot_local.sh join_passo1 --flag-a ...
   python3 scripts/compare_pilots.py runs/local_baseline runs/local_join_passo1
   ```

5. Se una combinazione peggiora o si rompe, si **spegne quel flag** e si va avanti. Il risultato va nel ledger.

## 5. Run grande

Checklist prima del lancio:

- [ ] Mini run con **tutti** i flag scelti accesi: completa, nessun nuovo graph break, memoria a posto.
- [ ] Pilot corto **sulla 3090** con gli stessi flag (`scripts/profile.sh`), per controllare memoria e throughput veri.
- [ ] Parametri nel range e token entro il limite (2.999.910.400).
- [ ] Commit pulito su main: il comando esatto e la revisione git finiscono nei log.
- [ ] Accordo su ore GPU e costi.
- [ ] Almeno **una settimana di margine** prima della scadenza, per poter rifare la run se va male.

```bash
GPU_ID=0 OUT_DIR=runs/candidate EXTRA_TRAIN_ARGS="--flag-a ... --flag-b ..." bash scripts/train.sh
```

Il confronto con la reference si fa sul tempo al target registrato in `metrics.jsonl` (`target_reached`), con la stessa strumentazione per entrambe le run.

## Scheda per ogni idea (copiatela nel ledger o in una issue)

```
Idea:
Chi:
Branch:
Flag (default = comportamento originale):
Ipotesi (perché dovrebbe arrivare prima al target):
Parametri in più:
Test aggiunti:
Mini run 3070 Ti: baseline vs idea (output di compare_pilots.py):
Decisione: entra nel join / no, perché:
```
