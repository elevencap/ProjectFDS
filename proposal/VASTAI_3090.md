# Prima sessione su una RTX 3090 noleggiata (Vast.ai)

Obiettivo della sessione 1: **diagnosi**, non ancora la run di reference. Durata ≈ 1–1,5 h di noleggio, setup compreso. Lo script `scripts/session1_3090.sh` fa tutto in ordine e si ferma da solo se la GPU non è una RTX 3090.

Account, pagamento e scelta dell'offerta sono **vostri**: questa guida dice cosa controllare, non noleggia nulla. Segue la guida rapida di Vast.ai che avete ricevuto (`vast_quickstart_updated.pdf`), con le differenze necessarie per MiniPLE indicate in **⚠**.

## 0. Prima di noleggiare: la chiave SSH (una volta sola)

In PowerShell, sul PC da cui vi collegate:

```powershell
ssh-keygen -t ed25519 -C "vast-ai"
```

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"
```

- Se esiste già una chiave Ed25519, **non** sovrascrivetela: riusate quella. Mettete una passphrase.
- Copiate tutta la riga che inizia con `ssh-ed25519` e incollatela in Vast.ai → **Keys** → salvate.
- La chiave privata (il file senza `.pub`) resta solo sul vostro PC: non va condivisa né messa nella repo.

## 1. Scegliere l'istanza

| Requisito | Valore | Perché |
|---|---|---|
| GPU | **1× RTX 3090** | Lo richiede la Traccia C (`docs/TRACKS.md:35`). **Non** la 3090 Ti: è un'altra scheda. |
| Tipo | **on-demand**, non *interruptible* | Per la run da ≈ 11 h serve un processo che non venga interrotto. |
| Container disk | **≥ 80 GB**, fissato alla creazione | Corpus ≈ 6 GB, ambiente ≈ 10 GB, checkpoint da 1,4 GB, cache di compilazione. Non si può ingrandire dopo. |
| Max CUDA | **≥ 12.8** (lo vedete nella scheda dell'offerta) | L'installer usa PyTorch 2.8 per CUDA 12.8. |
| CPU / RAM | ≥ 8 core, ≥ 32 GB | Data loader e thread di compilazione. |
| Affidabilità | la più alta disponibile, host "Verified" | Una macchina che cade a metà run costa tutta la run. |
| Rete | buon upload verso l'istanza | Serve se copiate il corpus da casa (passo 4). |

Template: uno con CUDA già configurato (Ubuntu 22.04 va bene). ⚠ **Non** serve un template con PyTorch già installato: l'installer del progetto crea un ambiente con le versioni esatte richieste.

Aspettate che lo stato diventi **Connect**: "Creating" significa che l'istanza si sta ancora preparando. Poi copiate il comando da **SSH Connect** → *Direct SSH Connect* (tipo `ssh -p PORTA root@IP`).

## 2. Collegarsi (VS Code Remote-SSH, o da terminale)

- In VS Code: estensione **Remote - SSH** → `Ctrl+Shift+P` → *Remote-SSH: Add New SSH Host…* → incollate il comando → Remote Explorer → connect → aprite `/workspace`.
- Oppure da PowerShell, incollando lo stesso comando.

**Primo comando sull'istanza**, prima di qualsiasi altra cosa:

```bash
nvidia-smi
```

Deve mostrare **"NVIDIA GeForce RTX 3090"**, 24 GB e nessun altro processo. Se è diverso, distruggete l'istanza e sceglietene un'altra.

## 3. Preparare l'ambiente

```bash
touch ~/.no_auto_tmux                      # disattiva il tmux automatico del template
cd /workspace
apt-get update && apt-get install -y git tmux rsync
tmux new -s miniple                        # tutto il lavoro lungo dentro tmux
```

⚠ **Python 3.12 e installer del progetto**, non il `python3 -m venv` + `pip install -r requirements.txt` della guida generica. Ubuntu 22.04 ha Python 3.10, mentre `scripts/install.sh` richiede 3.12 e installa versioni precise di PyTorch, FlashAttention e Liger:

```bash
python3 -m pip install --user uv
~/.local/bin/uv python install 3.12
PY312="$(~/.local/bin/uv python find 3.12)"
```

Il codice. Le nostre modifiche **non sono ancora committate**, quindi due strade:
- **(consigliata)** commit + push su `elevencap/ProjectFDS`, poi `git clone https://github.com/elevencap/ProjectFDS.git` in `/workspace` (`gh auth login` serve solo se la repo è privata);
- oppure copiare dalla WSL (comando eseguito *dalla WSL*):

  ```bash
  rsync -av -e "ssh -p PORTA" --exclude .venv --exclude data --exclude runs ~/ProjectFDS/ root@IP:/workspace/ProjectFDS/
  ```

Poi:

```bash
cd /workspace/ProjectFDS
PYTHON_BIN="$PY312" bash scripts/install.sh   # alla fine stampa versione di torch, flash-attn e nome della GPU
```

## 4. I dati (≈ 6 GB)

Il corpus da 3B token è in preparazione in locale (WSL, `~/ProjectFDS/data/ultrafineweb_3b`). Due modi per averlo sull'istanza:

- **Copiarlo dalla WSL**: sono gli stessi byte delle nostre run locali; il costo è il tempo di upload da casa.

  ```bash
  rsync -avP -e "ssh -p PORTA" ~/ProjectFDS/data/ultrafineweb_3b root@IP:/workspace/ProjectFDS/data/
  ```

- **Rigenerarlo sull'istanza** con lo stesso `prepare_data.py` e le revisioni fissate. In locale ci sono voluti **59 min** (13:17 → 14:17, ≈1,2 M token/s), e sull'istanza la paghereste a tariffa GPU; la rete del datacenter però può essere più veloce.

Dopo la copia, verificate i byte (dalla cartella del progetto sull'istanza):

```bash
cd /workspace/ProjectFDS/data/ultrafineweb_3b && sha256sum -c ../../proposal/DATA_ultrafineweb_3b.sha256
```

Tutte le righe devono dire `OK`.

In entrambi i casi lo script controlla i dati (`train.py --validate-data-only`) e ne salva gli SHA256, così reference e candidato useranno gli stessi byte.

## 5. Lanciare la sessione 1 (dentro tmux)

```bash
cd /workspace/ProjectFDS
bash scripts/session1_3090.sh
```

Per staccarsi da tmux senza fermare nulla: `Ctrl+B`, poi `D`. Per rientrare: `tmux attach -t miniple`. Per controllare la GPU da un altro terminale: `watch -n 1 nvidia-smi`.

Cosa fa, in ordine (≈ 30–45 min di GPU):
1. registra hardware e software (modello, UUID, driver, limite di potenza, frequenze, CPU, RAM, disco, pacchetti) e **si ferma** se la GPU non è una RTX 3090 o se ci sono altri processi;
2. esegue `verify_artifacts.py` e i test unitari;
3. controlla i dati preparati e ne salva gli SHA256;
4. lancia il microbenchmark H6 alla forma della 3090 (`bench_loss.py --rows 40960`), per confermare che Liger resta il più veloce anche con l'autotuning completo;
5. esegue il pilot di profiling: 300 update della ricetta invariata (`profile.sh`, finestra del profiler `100:3`). Misura graph break (H1), tempo di compilazione (H2), salvataggi (H3) e throughput per fase (D1);
6. impacchetta i log in `runs/session1_results.tar.gz` (senza checkpoint né trace grezza).

Scaricate il pacchetto sul vostro PC (da PowerShell o WSL):

```bash
scp -P PORTA root@IP:/workspace/ProjectFDS/runs/session1_results.tar.gz .
```

## 6. Run di reference + H4 (≈ 18 h, nella stessa istanza)

Dopo la sessione 1, se tutto è a posto, sempre dentro tmux:

```bash
cd /workspace/ProjectFDS
bash scripts/h4_3090.sh
```

**Per lasciarla andare di notte senza pagare a vuoto** (una volta sola: `uv tool install vastai`):

```bash
AUTO_STOP=1 bash scripts/h4_3090.sh
```

- All'avvio controlla che lo stop automatico funzioni: verifica `CONTAINER_ID` e `CONTAINER_API_KEY` e fa una chiamata innocua "start instance" sull'istanza già accesa. Se qualcosa non va si ferma **subito**, non dopo la notte.
- Alla fine, sia se è andato tutto bene sia se c'è stato un errore, aspetta 60 s e poi **ferma (stop, non destroy)** l'istanza: il disco con risultati e checkpoint resta, si paga solo lo spazio.
- Un `Ctrl+C` dato a mano **non** ferma l'istanza.

Cosa fa, in ordine:
1. **Run di reference** (≈ 11 h): la ricetta invariata con cooldown lineare. È il controllo obbligatorio della Traccia C. Salva `target.pt` al primo attraversamento del target, `stage1_end.pt` all'inizio del cooldown (update 12.817), un log della GPU al secondo (`gpu_dmon.log`) e lo stato di frequenze e potenza prima della run.
2. **Rami H4** (≈ 3,5 h ciascuno): ripartono da `stage1_end.pt` della reference e rifanno solo il cooldown, con `--decay-shape 1-sqrt` e poi `1-square`. La reference stessa fa da braccio lineare (in locale il rumore del resume era ≤ 1e-4). Con `H4_SHAPES="1-sqrt 1-square linear-0.7"` si aggiunge un terzo ramo.
3. **Riassunto**: `runs/h4_summary.md` contiene, per ogni forma, il primo attraversamento programmato, la CE finale, la curva di validazione nel cooldown e i token/s per fase. In più `runs/h4_results.tar.gz` con tutti i log, senza checkpoint.

Se lo rilanciate, salta le parti già finite. Una reference interrotta **non** viene ripresa in automatico, perché il suo timer non sarebbe più quello di un unico processo: in quel caso si decide a mano.

Costo indicativo al prezzo dell'offerta scelta (0,223 $/h): ≈ 18 h → ≈ 4 $, più banda e spazio su disco.

Scaricate i risultati:

```bash
scp -P PORTA root@IP:/workspace/ProjectFDS/runs/h4_results.tar.gz .
```

## 7. Dopo la sessione

- **Stop** (quadrato): la GPU non si paga più, ma il disco resta e lo spazio si paga. Al riavvio potreste dover aspettare che la GPU torni libera.
- **Destroy** (cestino): cancella tutto il container. Prima verificate di aver copiato i risultati.
- Se la run di reference parte entro pochi giorni, conviene *stop*, per non rifare installazione e dati.
- La copia di riferimento del codice è GitHub; l'istanza è calcolo temporaneo.
- Con i risultati della sessione 1 si applica la regola di decisione della proposta. Poi si decide la run di reference (≈ 11 h), obbligatoria prima di dichiarare qualsiasi accelerazione (`docs/PROTOCOL.md:54`).
- Annotate nel diario (`proposal/DIARIO.md`) l'offerta scelta: GPU, prezzo all'ora, CPU, disco, affidabilità.
